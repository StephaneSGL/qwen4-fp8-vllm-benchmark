"""Interpréteur borné pour l'expression de retour d'une petite fonction Python entière."""
import ast
import operator

ARITHMETIC = {ast.Add:operator.add, ast.Sub:operator.sub, ast.Mult:operator.mul,
              ast.Mod:operator.mod, ast.FloorDiv:operator.floordiv}
COMPARE = {ast.Eq:operator.eq, ast.NotEq:operator.ne, ast.Lt:operator.lt, ast.LtE:operator.le,
           ast.Gt:operator.gt, ast.GtE:operator.ge}
UNARY = {ast.UAdd:operator.pos, ast.USub:operator.neg, ast.Not:operator.not_}
FUNCTIONS = {"abs":abs, "min":min, "max":max}


def evaluate(node, env):
    if isinstance(node, ast.Constant) and type(node.value) is int and node.value.bit_length() <= 63:
        return node.value
    if isinstance(node,ast.Name):
        return env[node.id]
    if isinstance(node,ast.BinOp) and type(node.op) in ARITHMETIC:
        value = ARITHMETIC[type(node.op)](evaluate(node.left,env),evaluate(node.right,env))
        if type(value) is int and value.bit_length() <= 63:
            return value
    if isinstance(node,ast.UnaryOp) and type(node.op) in UNARY:
        return UNARY[type(node.op)](evaluate(node.operand, env))
    if isinstance(node,ast.Compare):
        left = evaluate(node.left,env)
        for op,rhs in zip(node.ops,node.comparators):
            right = evaluate(rhs,env)
            if not COMPARE[type(op)](left,right):
                return False
            left = right
        return True
    if isinstance(node,ast.IfExp):
        return evaluate(node.body if evaluate(node.test,env) else node.orelse,env)
    if isinstance(node,ast.Call) and isinstance(node.func,ast.Name) and node.func.id in FUNCTIONS and not node.keywords and 1 <= len(node.args) <= 5:
        return FUNCTIONS[node.func.id](*(evaluate(arg,env) for arg in node.args))
    raise ValueError("Expression hors du sous-ensemble d'entiers")


def grade_expression(source, contract):
    if len(source) > 1024:
        return False
    try:
        node = ast.parse(source, mode="eval")
        if len(list(ast.walk(node))) > 100:
            return False
        params = contract["params"]
        for args,expected in contract["vectors"]:
            value = evaluate(node.body,dict(zip(params,args)))
            if type(value) is not int or value != expected:
                return False
        return True
    except (SyntaxError, KeyError, ValueError, ArithmeticError, TypeError, RecursionError):
        return False
