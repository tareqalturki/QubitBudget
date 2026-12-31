"""Noiseless graph-state LC and independent CZ-QPD research engine.

The core package remains dependency-free; this module uses the research NumPy extra.
Bit convention: vertex 0 is the least significant computational basis bit.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations, product, permutations
import math
import numpy as np
from .graph import Graph
from .partition import Partition, validate_partition

Pauli = tuple[str, int]


def local_complement(g: Graph, v: int) -> Graph:
    if not 0 <= v < g.num_vertices:
        raise ValueError("vertex out of range")
    neighbours = [b if a == v else a for a,b in g.edges if v in (a,b)]
    return Graph(g.num_vertices, tuple(set(g.edges) ^ set(combinations(sorted(neighbours),2))))


def transform_pauli(g: Graph, p: Pauli, v: int) -> Pauli:
    """For |G'> = U|G>, return U P U†. LC uses Rx(+pi/2), Rz(-pi/2)."""
    text, sign = p
    if len(text) != g.num_vertices or sign not in (-1,1) or set(text)-set("IXYZ"):
        raise ValueError("invalid Pauli")
    if not 0 <= v < g.num_vertices:
        raise ValueError("vertex out of range")
    chars = list(text)
    rx = {"I":("I",1),"X":("X",1),"Y":("Z",1),"Z":("Y",-1)}
    rz = {"I":("I",1),"Z":("Z",1),"X":("Y",-1),"Y":("X",1)}
    chars[v], s = rx[chars[v]]
    sign *= s
    for a,b in g.edges:
        if v in (a,b):
            u = b if a == v else a
            chars[u],s = rz[chars[u]]
            sign *= s
    return "".join(chars),sign


def stabilizers(g: Graph) -> list[Pauli]:
    out = []
    for v in range(g.num_vertices):
        chars = ["I"]*g.num_vertices
        chars[v] = "X"
        for a,b in g.edges:
            if v in (a,b):
                chars[b if a == v else a] = "Z"
        out.append(("".join(chars),1))
    return out


def graph_vector(g: Graph) -> np.ndarray:
    ids = np.arange(1 << g.num_vertices)
    phase = np.ones(ids.size, dtype=complex)
    for a,b in g.edges:
        phase *= 1-2*((ids>>a & 1)*(ids>>b & 1))
    return phase / math.sqrt(ids.size)


def _pauli_mean(state: np.ndarray, text: str) -> float:
    if state.size != 1 << len(text) or set(text)-set("IXYZ"):
        raise ValueError("invalid Pauli")
    idx = np.arange(state.size)
    dest = idx.copy()
    phase = np.ones(idx.size,dtype=complex)
    for v,ch in enumerate(text):
        bit = idx>>v & 1
        if ch in "XY":
            dest ^= 1<<v
        if ch in "YZ":
            phase *= 1-2*bit
        if ch == "Y":
            phase *= 1j
    return float(np.real(np.vdot(state[dest],phase*state)))


def graph_expectation(g: Graph, p: Pauli) -> float:
    return p[1]*_pauli_mean(graph_vector(g),p[0])


@lru_cache(None)
def _edges(n: int):
    return tuple(combinations(range(n),2))


def _mask(g: Graph) -> int:
    own = set(g.edges)
    return sum(1<<i for i,e in enumerate(_edges(g.num_vertices)) if e in own)


def _graph(n: int, mask: int) -> Graph:
    return Graph(n,tuple(e for i,e in enumerate(_edges(n)) if mask>>i & 1))


@lru_cache(None)
def _lc_tables(n):
    index = {e:i for i,e in enumerate(_edges(n))}
    incident = [[(u,1<<index[tuple(sorted((u,v)))]) for u in range(n) if u!=v] for v in range(n)]
    toggles = [[sum(1<<index[e] for e in combinations([u for u in range(n) if u!=v and mask>>u & 1],2))
                for mask in range(1<<n)] for v in range(n)]
    return incident,toggles


@lru_cache(maxsize=64)
def _orbit(n, start):
    incident,toggles = _lc_tables(n)
    paths = {start:()}
    queue = deque([start])
    while queue:
        cur = queue.popleft()
        for v in range(n):
            nb = sum(1<<u for u,edge in incident[v] if cur & edge)
            nxt = cur ^ toggles[v][nb]
            if nxt not in paths:
                paths[nxt] = paths[cur]+(v,)
                queue.append(nxt)
    return paths


@lru_cache(None)
def _partitions(n,cap):
    if not 1 <= cap or not 1 <= n <= 8:
        raise ValueError("research exact optimiser supports 1..8 vertices")
    result = []
    def grow(v,blocks):
        if v == n:
            result.append(tuple(tuple(b) for b in blocks))
            return
        for block in blocks:
            if len(block)<cap:
                block.append(v)
                grow(v+1,blocks)
                block.pop()
        blocks.append([v])
        grow(v+1,blocks)
        blocks.pop()
    grow(0,[])
    result.sort()
    masks = []
    for blocks in result:
        masks.append(sum(1<<i for i,(a,b) in enumerate(_edges(n)) if not any(a in bl and b in bl for bl in blocks)))
    return result,np.array(masks,dtype=np.uint32),np.array([len(b) for b in result],dtype=np.int16)


_POP = np.array([i.bit_count() for i in range(1<<14)],dtype=np.int16)


def _pop(a):
    return _POP[a & 0x3fff]+_POP[a>>14]


@dataclass(frozen=True)
class Design:
    graph: Graph
    partition: Partition
    cuts: int
    steps: tuple[int,...]
    orbit_size: int


def optimise(g: Graph, cap: int=4, lc: bool=False) -> Design:
    n = g.num_vertices
    blocks,masks,counts = _partitions(n,cap)
    start = _mask(g)
    paths = _orbit(n,start) if lc else {start:()}
    best = None
    for offset in range(0,len(paths),128):
        chunk = np.array(sorted(paths)[offset:offset+128],dtype=np.uint32)
        cuts = _pop(chunk[:,None] & masks[None,:])
        score = cuts*(n+1)+counts
        row,col = np.unravel_index(np.argmin(score),score.shape)
        key = (int(cuts[row,col]),int(counts[col]),int(chunk[row]),int(col))
        if best is None or key<best:
            best=key
    k,s,chosen,col=best
    return Design(_graph(n,chosen),Partition(blocks[col]),k,paths[chosen],len(paths))


@lru_cache(maxsize=128)
def _orbit_class(n,start):
    paths=_orbit(n,start)
    indexed={e:i for i,e in enumerate(_edges(n))}
    # Isomorphism invariant: minimise degree sequence first, then adjacency
    # over permutations inside equal-degree groups. Minimise across LC orbit.
    candidates=[]
    best_degree=None
    for mask in paths:
        g=_graph(n,mask)
        degree=[0]*n
        for a,b in g.edges:
            degree[a]+=1; degree[b]+=1
        seq=tuple(sorted(degree))
        if best_degree is None or seq<best_degree:
            best_degree=seq; candidates=[]
        if seq==best_degree:
            candidates.append((g,degree))
    best_mask=None
    for g,degree in candidates:
        groups=[[v for v in range(n) if degree[v]==d] for d in sorted(set(degree))]
        for order in product(*(tuple(permutations(group)) for group in groups)):
            flat=tuple(v for group in order for v in group)
            remap={v:i for i,v in enumerate(flat)}
            code=sum(1<<indexed[tuple(sorted((remap[a],remap[b])))] for a,b in g.edges)
            if best_mask is None or code<best_mask:
                best_mask=code
    return f"{n}:{','.join(map(str,best_degree))}:{best_mask:x}"


def lc_class(g: Graph) -> str:
    return _orbit_class(g.num_vertices,_mask(g))


def transformed_observables(original: Graph, design: Design, observables: list[Pauli]) -> list[Pauli]:
    g=original
    result=list(observables)
    for v in design.steps:
        result=[transform_pauli(g,p,v) for p in result]
        g=local_complement(g,v)
    if g!=design.graph:
        raise ValueError("LC path does not reach design graph")
    return result


# RZZ(pi/2) has a six-term decomposition of coefficient +/-1/2:
# I*I, Z*Z, R+*M, -R-*M, M*R+, -M*R-.
# M is Z measurement with signed result, R± = Rz(±pi/2).
# CZ additionally has Rz(-pi/2) on both endpoints (global phase irrelevant).
_QPD = (("I","I",1),("Z","Z",1),("+","M",1),("-","M",-1),("M","+",1),("M","-",-1))
_PHASE = {"I":1,"Z":-1,"+":1j,"-":-1j,"M":1}


class CutEstimator:
    def __init__(self,g: Graph,partition: Partition,cap:int=4):
        validate_partition(g,partition,cap)
        self.graph=g
        self.partition=partition
        self.where={v:(i,j) for i,block in enumerate(partition.blocks) for j,v in enumerate(block)}
        self.cuts=tuple((a,b) for a,b in g.edges if self.where[a][0]!=self.where[b][0])
        self.k=len(self.cuts)
        if self.k>3:
            raise ValueError("pilot QPD explicitly enumerates at most three cuts")
        self.gamma=3**self.k
        self.terms=tuple(product(range(6),repeat=self.k))
        self.states=[]
        for i,block in enumerate(partition.blocks):
            edges=tuple((self.where[a][1],self.where[b][1]) for a,b in g.edges if self.where[a][0]==self.where[b][0]==i)
            self.states.append(graph_vector(Graph(len(block),edges)))
        self._cache={}

    def _local_mean(self,state,ops,text):
        ids=np.arange(state.size)
        vec=state.copy()
        measured={}
        for vertex,op in ops:
            bit=ids>>vertex & 1
            vec*=np.where(bit,(-1j)*_PHASE[op],1)
            if op=="M":
                measured[vertex]=measured.get(vertex,0)+1
        # Sum actual projected subcircuit probabilities weighted by signed
        # intermediate outcomes (no normalisation of projected vectors).
        total=0.0
        keys=list(measured)
        for outcome in product((0,1),repeat=len(keys)):
            mask=np.ones(ids.size,dtype=bool)
            sign=1
            for v,b in zip(keys,outcome):
                mask &= (ids>>v & 1)==b
                sign*=(-1)**(b*measured[v])
            total+=sign*_pauli_mean(vec*mask,text)
        return total

    def _tables(self,p: Pauli):
        if p in self._cache:
            return self._cache[p]
        text,sign=p
        if len(text)!=self.graph.num_vertices or sign not in (-1,1):
            raise ValueError("invalid Pauli")
        signs=[]; means=[]
        cache={}
        for term in self.terms:
            ops=[[] for _ in self.states]
            weight=sign
            for (a,b),j in zip(self.cuts,term):
                left,right,s=_QPD[j]; weight*=s
                for v,op in ((a,left),(b,right)):
                    i,local=self.where[v]
                    ops[i].append((local,op))
            row=[]
            for i,block in enumerate(self.partition.blocks):
                key=(i,tuple(ops[i]))
                if key not in cache:
                    cache[key]=self._local_mean(self.states[i],ops[i],"".join(text[v] for v in block))
                row.append(cache[key])
            signs.append(weight); means.append(row)
        result=np.asarray(signs,dtype=np.int8),np.asarray(means,dtype=float)
        if np.max(np.abs(result[1]))>1+1e-12:
            raise ArithmeticError("invalid local expectation")
        self._cache[p]=result
        return result

    def exact(self,p: Pauli) -> float:
        signs,means=self._tables(p)
        return float((0.5**self.k)*np.sum(signs*np.prod(means,axis=1)))

    def sample(self,p: Pauli,n:int,rng:np.random.Generator,*,batch:bool) -> float:
        if n<1:
            raise ValueError("sample count must be positive")
        signs,means=self._tables(p)
        if batch:
            q=(1+float(np.mean(signs*np.prod(means,axis=1))))/2
            if not -1e-12<=q<=1+1e-12:
                raise ArithmeticError("invalid probability")
            plus=rng.binomial(n,min(1,max(0,q)))
            return float(self.gamma*(2*plus/n-1))
        # Draw each complete QPD sample, then independent signed outcomes
        # from the actual probabilities for its selected fragment circuits.
        chosen=rng.integers(0,len(signs),size=n)
        signed=signs[chosen].copy()
        for j in range(means.shape[1]):
            signed*=np.where(rng.random(n)<(1+means[chosen,j])/2,1,-1).astype(np.int8)
        return float(self.gamma*np.mean(signed))


def budget(m,s_base,s_new,n_base):
    if min(m,s_base,s_new,n_base)<1:
        raise ValueError("positive resource counts required")
    b=m*s_base*n_base
    n=b//(m*s_new)
    if n<1:
        raise ValueError("insufficient budget")
    return b,n,b-m*s_new*n


def nrmse(actual,reference):
    a=np.asarray(actual,dtype=float); r=np.asarray(reference,dtype=float)
    if a.shape!=r.shape or not a.size:
        raise ValueError("nonempty matching observations required")
    return float(np.sqrt(np.mean(np.square(a-r))))
