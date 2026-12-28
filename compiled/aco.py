"""Constrained acquisition-conditioned oracle (ACO).
See Valancius et al., ICML 2024, Algorithm 1. Exact subset search under
the shared, finite conditional model. The matched cap, release ledger,
and strict fallback are additions for this problem.
"""
import numpy as np
def prepare(p,limits):
    g=p.g
    # For each state, enumerate all fixed subsets whose total charge
    # fits each completion, and all corresponding terminal states.
    floor=g.reduce(limits[None],np.minimum)[0,p.states]
    tables=[]
    for i,s in enumerate(p.states):
        hidden=(g.state[s]==2)
        masks=np.where(((g.bits<=hidden).all(1)) & (p.fee[i]+g.bits@p.price<=floor[i]))[0]
        if len(masks)==1:continue
        leaves=[]
        for mask in masks:
            inds=np.flatnonzero(g.bits[mask])
            vals=g.world[:2**len(inds),g.d-len(inds):]
            states=p.rev[s-(2-vals)@g.place[inds]]
            assert (states>=0).all()
            leaves.append(states)
        single=np.flatnonzero(g.bits[masks].sum(1)==1)
        cols=g.bits[masks[single]].argmax(1)
        tables.append((i,masks,single,cols,np.hstack(leaves),np.cumsum([0]+[len(a) for a in leaves[:-1]])))
    return tables
def decide(p,penalty,tau,tables,strict):
    # Negated surrogate risk including the debit price and eventual fee.
    open_value=p.any-np.broadcast_to(penalty,(p.nr,))[:,None]
    terminal=np.where(open_value>p.cert,p.aa,p.ca)
    mass_value=(np.maximum(open_value,p.cert)-tau*p.fee/p.price.sum())*p.mass
    policy=np.where(np.isfinite(mass_value),terminal,strict).astype(np.int16)
    for i,masks,single,cols,leaves,starts in tables:
        q=np.add.reduceat(mass_value[:,leaves],starts,axis=1)
        # Empty subset wins ties. If no feasible subset certifies in every
        # completion, the strict optimal tree supplies a viable next query.
        pick=q.argmax(1)
        go=np.flatnonzero(pick>0)
        if not len(go):continue
        allowed=p.g.bits[masks[pick[go]]][:,cols].astype(bool)
        # Rank one-step terminal utility without its acquisition charge.
        score=q[go][:,single]+tau*p.mass[i]*p.price[cols]/p.price.sum()
        # If no member certifies after one observation, use lowest feature index.
        best=np.where(allowed,score,-np.inf).argmax(1)
        best=np.where(allowed[np.arange(len(best)),best],best,allowed.argmax(1))
        policy[go,i]=45+cols[best]
    return policy
