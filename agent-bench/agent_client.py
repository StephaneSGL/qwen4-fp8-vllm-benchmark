"""Bounded, streaming evaluation of Qwen4's native multi-turn OpenAI tool protocol."""
from __future__ import annotations

from contextlib import contextmanager
from copy import deepcopy
import hashlib
import http.client
import json
from pathlib import Path
import socket
from threading import Timer
import time
from urllib.parse import urlsplit

# Derived with Qwen4's frozen tokenizer, including the system role and newline.
XHIGH = [248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 830, 11553, 13]
GENERATE_THINK = [248045, 74455, 198, 248068]
TEMPLATE = {'enable_thinking': True, 'reasoning_effort': 'xhigh', 'preserve_thinking': True}


class EpisodeStop(Exception):
    def __init__(self, status, message):
        super().__init__(message)
        self.status = status


def require(test, message):
    if not test:
        raise EpisodeStop('protocol_error', message)


def encode(value):
    return json.dumps(value, separators=(',', ':'), ensure_ascii=False, allow_nan=False)


def digest(value):
    return hashlib.sha256(encode(value).encode()).hexdigest()


def expect_ids(value):
    require(type(value) is list and all(type(n) is int and n >= 0 for n in value), 'Invalid token IDs')
    return value


def attest(ids):
    require(ids[:len(XHIGH)] == XHIGH and ids[-len(GENERATE_THINK):] == GENERATE_THINK,
            'Actual prompt lacks the native xhigh prefix or open assistant thinking suffix')


@contextmanager
def request(base, endpoint, body, deadline, timeout_s):
    parsed = urlsplit(base)
    if parsed.scheme != 'http' or parsed.hostname not in ('127.0.0.1','localhost','::1') or parsed.path.rstrip('/') not in ('','/v1'):
        raise ValueError('Expected a loopback HTTP server root or /v1')
    limit = min(deadline, time.monotonic() + timeout_s)
    remaining = limit - time.monotonic()
    if remaining <= 0:
        raise EpisodeStop('timeout','Episode deadline reached')
    conn = http.client.HTTPConnection(parsed.hostname,parsed.port,timeout=remaining)
    alarm = None
    try:
        conn.connect()
        sock = conn.sock
        def interrupt():
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
        alarm = Timer(max(0,limit-time.monotonic()),interrupt)
        alarm.daemon = True
        alarm.start()
        conn.request('POST',endpoint,encode(body).encode(),{'Content-Type':'application/json','Accept':'text/event-stream, application/json'})
        with conn.getresponse() as response:
            if response.status != 200:
                raise EpisodeStop('http_error', f'{endpoint}: HTTP {response.status}, {response.read(3000).decode(errors="replace")}')
            yield response
    except (OSError, http.client.HTTPException, EpisodeStop) as exc:
        if time.monotonic() >= limit or isinstance(exc, TimeoutError):
            raise EpisodeStop('timeout', f'{endpoint} timed out') from exc
        raise
    finally:
        if alarm:
            alarm.cancel()
        conn.close()


def join_calls(calls, fragments):
    for frag in fragments:
        index = frag.get('index')
        require(type(index) is int and index >= 0,'Tool call lacks an index')
        call = calls.setdefault(index,{'id':'','type':'function','function':{'name':'','arguments':''}})
        require(frag.get('type') in (None,'function'),'Unknown tool call type')
        if frag.get('id'):
            # vLLM sends a complete native ID when the call is opened.
            require(not call['id'] or call['id']==frag['id'],'Conflicting tool call IDs')
            call['id'] = frag['id']
        for field in ('name','arguments'):
            value = (frag.get('function') or {}).get(field)
            if value is not None:
                require(isinstance(value,str),'Non-string streamed function field')
                call['function'][field] += value


def classify(ids):
    # The prompt already opened <think>. Count exact raw output IDs by span.
    mode = 'reasoning'
    counts = dict(reasoning=0,content=0,tool=0,control=0)
    for token in ids:
        if token in (248044,248045,248046,248058,248059,248068,248069):
            counts['control'] += 1
            if token in (248059,248069):
                mode='content'
            elif token==248058:
                mode='tool'
            elif token==248068:
                mode='reasoning'
        else:
            counts[mode] += 1
    return counts


def read_turn(response, expected_ids, model, start, progress):
    out_ids, calls, content, reasoning = [], {}, [], []
    ttft = first_content = None
    usage = reason = response_id = None
    done = saw_prompt = False
    for raw in response:
        line=raw.strip()
        if not line or line.startswith(b':'):
            continue
        require(line.startswith(b'data:'),'Unexpected SSE field')
        data=line[5:].strip()
        if data==b'[DONE]':
            done=True
            break
        event=json.loads(data)
        require('error' not in event,f'Stream error: {event.get("error")}')
        require(event.get('model')==model,'Unexpected model on streamed response')
        if response_id is None:
            response_id=event.get('id')
        require(bool(response_id) and event.get('id')==response_id,'Inconsistent SSE response ID')
        if event.get('prompt_token_ids') is not None:
            actual=expect_ids(event['prompt_token_ids'])
            attest(actual)
            require(actual==expected_ids,'Chat and /tokenize produced different prompt IDs')
            saw_prompt=True
            progress['chat_attested']=True
        if event.get('usage') is not None:
            usage=event['usage']
        for choice in event.get('choices',[]):
            require(choice.get('index')==0,'Unexpected completion choice')
            ids=expect_ids(choice.get('token_ids') or [])
            if ids and ttft is None:
                ttft=time.monotonic()-start
            out_ids.extend(ids)
            progress.update(observed_output_tokens=len(out_ids),ttft_s=ttft)
            delta=choice.get('delta') or {}
            if delta.get('content'):
                if first_content is None:
                    first_content=time.monotonic()-start
                content.append(delta['content'])
            thought=delta.get('reasoning') or delta.get('reasoning_content')
            if thought:
                reasoning.append(thought)
            join_calls(calls, delta.get('tool_calls') or [])
            if choice.get('finish_reason') is not None:
                require(reason is None,'Duplicate finish_reason')
                reason=choice['finish_reason']
    require(done and saw_prompt and usage is not None and reason is not None,'Incomplete SSE or missing actual prompt/usage')
    require(usage.get('prompt_tokens')==len(expected_ids) and usage.get('completion_tokens')==len(out_ids),
            'Streamed token IDs disagree with usage')
    require(ttft is not None and out_ids,'No generated token')
    elapsed=time.monotonic()-start
    usage_reason=(usage.get('completion_tokens_details') or {}).get('reasoning_tokens')
    require(type(usage_reason) is int and 0<=usage_reason<=len(out_ids),'Missing reasoning counter from the vLLM parser')
    spans=classify(out_ids)
    msg={'role':'assistant','content': ''.join(content) or None}
    if reasoning:
        msg['reasoning']=''.join(reasoning)
    if calls:
        require(sorted(calls)==list(range(len(calls))),'Missing tool call fragment')
        ordered=[calls[i] for i in sorted(calls)]
        require(all(c['id'] and c['function']['name'] for c in ordered) and len({c['id'] for c in ordered})==len(ordered),
                'Missing tool name or duplicate/empty call ID')
        msg['tool_calls']=ordered
    metrics={'response_id':response_id,'finish_reason':reason,'prompt_sha256':digest(expected_ids),
             'output_sha256':digest(out_ids),'prompt_tokens':len(expected_ids),'completion_tokens':len(out_ids),
             'reasoning_tokens':usage_reason,'raw_token_spans':spans,'content_tokens':spans['content'],
             'ttft_s':ttft,'first_content_s':first_content,'model_elapsed_s':elapsed,
             'cached_tokens':(usage.get('prompt_tokens_details') or {}).get('cached_tokens')}
    return msg,metrics,out_ids


def run_episode(base, model, task, path, *, context_limit=16384, max_completion_tokens=4096,
                total_completion_budget=12288, max_turns=24, max_tool_calls=32, deadline=None, timeout_s=180):
    """Execute a fresh task. deadline is an absolute time.monotonic() value in this process."""
    if min(context_limit,max_completion_tokens,total_completion_budget,max_turns,max_tool_calls,timeout_s)<=0:
        raise ValueError('All episode budgets must be positive')
    messages=deepcopy(task.messages)
    tools=deepcopy(task.tools)
    start=time.monotonic()
    limit=float('inf') if deadline is None else deadline
    result=dict(status='running',passed=False,state_ok=False,final_ok=False,turns=0,tool_calls=0,
                tool_errors=0,repairs=0,attempted_turns=0,prompt_tokens=0,completion_tokens=0,reasoning_tokens=0,
                content_tokens=0,model_elapsed_s=0.0,initial_prompt_sha256=None,
                initial_input_sha256=digest([messages,tools]),initial_chat_attested=False,turn_metrics=[],partial_turn=None)
    outstanding=set()
    final=''
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('x',encoding='utf-8') as log:
        def record(event,**data):
            log.write(encode(dict(event=event,**data))+'\n');log.flush()
        result['limits']=dict(context=context_limit,completion=max_completion_tokens,total=total_completion_budget,turns=max_turns,calls=max_tool_calls,timeout_s=timeout_s)
        record('initial',messages=messages,tools=tools,model=model,template=TEMPLATE,limits=result['limits'])
        try:
            while result['turns']<max_turns:
                remaining=total_completion_budget-result['completion_tokens']
                if remaining<=0:
                    raise EpisodeStop('token_budget','Cumulative completion budget exhausted')
                token_body={'model':model,'messages':messages,'tools':tools,'chat_template_kwargs':TEMPLATE}
                with request(base,'/tokenize',token_body,limit,timeout_s) as response:
                    token_data=json.load(response)
                ids=expect_ids(token_data['tokens'])
                attest(ids)
                require(token_data.get('count')==len(ids) and type(token_data.get('max_model_len')) is int,'Malformed /tokenize response')
                bound=min(context_limit,token_data['max_model_len'])
                demand=min(remaining,max_completion_tokens,bound-len(ids))
                if demand<=0:
                    raise EpisodeStop('context_budget','No generation space left in the context')
                if result['turns']==0:
                    result['initial_prompt_sha256']=digest(ids)
                body={**token_body,'stream':True,'stream_options':{'include_usage':True},'return_token_ids':True,
                      'include_reasoning':True,'reasoning_effort':'xhigh','temperature':0.0,'seed':1,
                      'max_completion_tokens':demand,'tool_choice':'auto'}
                record('turn_start',turn=result['turns']+1,prompt_sha256=digest(ids),request_sha256=digest(body),prompt_tokens=len(ids),max_completion_tokens=demand)
                result['attempted_turns']+=1
                partial={'turn':result['attempted_turns'],'chat_attested':False,'observed_output_tokens':0,'ttft_s':None}
                result['partial_turn']=partial
                model_start=time.monotonic()
                with request(base,'/v1/chat/completions',body,limit,timeout_s) as response:
                    msg,metrics,out=read_turn(response,ids,model,model_start,partial)
                require(len(out)<=demand,'Server exceeded completion limit')
                if result['attempted_turns']==1:
                    result['initial_chat_attested']=partial['chat_attested']
                result['partial_turn']=None
                result['turns']+=1
                result['turn_metrics'].append(metrics)
                for key in ('prompt_tokens','completion_tokens','reasoning_tokens','content_tokens','model_elapsed_s'):
                    result[key]+=metrics[key]
                messages.append(msg)
                record('assistant',message=msg,metrics=metrics,output_token_ids=out)
                reason=metrics['finish_reason']
                if reason=='length':
                    raise EpisodeStop('length','Server reached per-turn completion/context cap')
                calls=msg.get('tool_calls',[])
                if not calls:
                    require(reason=='stop','Unexpected terminal reason without tool calls')
                    final=msg['content'] or ''
                    result['status']='completed'
                    break
                require(reason=='tool_calls','Native calls and finish reason disagree')
                if result['tool_calls']+len(calls)>max_tool_calls:
                    raise EpisodeStop('tool_budget','Batch would exceed cumulative tool-call budget')
                for call in calls:
                    name=call['function']['name']
                    args=json.loads(call['function']['arguments'])
                    require(type(args) is dict,'Native tool arguments must be a JSON object')
                    answer=task.call(name,args)
                    require(type(answer) is dict,'Task returned non-object tool result')
                    result['tool_calls']+=1
                    if answer.get('error') is not None or answer.get('ok') is not True:
                        result['tool_errors']+=1; outstanding.add(name)
                    elif name in outstanding:
                        result['repairs']+=1; outstanding.remove(name)
                    tool_msg={'role':'tool','tool_call_id':call['id'],'content':encode(answer)}
                    messages.append(tool_msg)
                    record('tool',message=tool_msg,name=name)
            else:
                raise EpisodeStop('turn_budget','Maximum assistant turns reached')
        except EpisodeStop as exc:
            result.update(status=exc.status,error=str(exc))
        except (socket.timeout,TimeoutError) as exc:
            result.update(status='timeout',error=str(exc))
        except (http.client.HTTPException,OSError) as exc:
            result.update(status='transport_error',error=str(exc))
        except (ValueError,KeyError,TypeError) as exc:
            result.update(status='protocol_error',error=str(exc))
        if result['partial_turn'] is not None:
            result['partial_turn']['elapsed_s']=time.monotonic()-model_start
            if result['attempted_turns']==1:
                result['initial_chat_attested']=result['partial_turn']['chat_attested']
        grade=task.grade(final)
        result.update(grade)
        result['passed']=bool(result['status']=='completed' and grade['passed'])
        if result['status']=='completed' and not result['passed']:
            result['status']='wrong_final'
        result['wall_s']=time.monotonic()-start
        result['final_text']=final
        record('result',result=result)
    return result
