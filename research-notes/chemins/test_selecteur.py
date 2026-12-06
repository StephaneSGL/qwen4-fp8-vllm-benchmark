import itertools
import torch
from selecteur import chemins_glouton, chemins_viterbi, logs_chemin


def check():
    g=torch.Generator().manual_seed(512)
    graphs=0
    for steps,k in ((1,1),(1,4),(2,3),(3,4),(4,3),(5,2)):
        scores=torch.randn(20,steps,k,k,generator=g)
        paths=list(itertools.product(range(k),repeat=steps))
        reference=torch.stack([logs_chemin(scores,torch.tensor(p)[None,:].expand(20,-1)).sum(1) for p in paths],dim=1)
        ref_score,idx=reference.max(1)
        selected=chemins_viterbi(scores)
        assert torch.equal(selected,torch.tensor(paths)[idx])
        torch.testing.assert_close(ref_score,logs_chemin(scores,selected).sum(1))
        row_shift=100*torch.randn(20,steps,k,1,generator=g)
        assert torch.equal(chemins_viterbi(scores+row_shift),selected)
        assert torch.equal(chemins_glouton(scores+row_shift),chemins_glouton(scores))
        graphs+=20
    # Raw logits lead to an arbitrary path preference when a constant is added
    # to one predecessor row. Unit-temperature conditional probabilities are invariant.
    base=torch.tensor([[[[0.3,0.0],[0.3,0.0]],[[0.,0.],[-0.5,2.]]]])
    assert chemins_glouton(base).tolist()==[[0,0]]
    assert chemins_viterbi(base).tolist()==[[1,1]]
    assert torch.equal(chemins_viterbi(torch.zeros(3,4,2,2)),torch.zeros(3,4,dtype=torch.long))
    return dict(random_exhaustive_lattices=graphs,all_equal_tie='index_0',
                row_shift_invariance=True,greedy_counterexample=True)


if __name__=='__main__':
    torch.set_num_threads(1)
    print(check())
