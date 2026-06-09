import numpy as np

from pysat.formula import IDPool, CNF
from pysat.card import CardEnc, EncType, ITotalizer


def encode_base_network(bnn, x_orig, epsilon):
    vpool = IDPool()
    cnf = CNF()

    n_input = bnn.W1.shape[1]
    x_vars = [vpool.id(('x', i)) for i in range(n_input)]

    # Perturbation budget
    diff_lits = []
    for i in range(n_input):
        diff_lits.append(-x_vars[i] if x_orig[i] == 1 else x_vars[i])
    
    budget = CardEnc.atmost(lits=diff_lits, bound=epsilon, vpool=vpool,
                            encoding=EncType.sortnetwrk)
    cnf.extend(budget.clauses)

    # Hidden layer 1
    h1_vars = []
    for j in range(bnn.W1.shape[0]):
        out_var = vpool.id(('h1', j))
        h1_vars.append(out_var)
        t = bnn.t1[j]
        flip = bnn.flip1[j]

        P_0 = sum(1 for i in range(n_input) if bnn.W1[j, i] == x_orig[i])
        max_pop = P_0 + epsilon
        min_pop = P_0 - epsilon
        
        if max_pop < t:
            cnf.append([-out_var if not flip else out_var])
        elif min_pop >= t:
            cnf.append([out_var if not flip else -out_var])
        else:
            in_lits = [x_vars[i] if bnn.W1[j, i] == 1 else -x_vars[i] for i in range(n_input)]
            encode_neuron(cnf, vpool, in_lits, t, flip, out_var, fan_in=n_input)

    return cnf, vpool, x_vars, h1_vars


def encode_single_comparison(cnf, vpool, h1_vars, bnn, target_class, adv_class):
    """Encodes the condition: k_target > k_adv_class."""
    n2 = bnn.W2.shape[1]
    W_t = bnn.W2[target_class]
    W_c = bnn.W2[adv_class]

    differing = [i for i in range(n2) if W_t[i] != W_c[i]]
    d = len(differing)

    if d == 0:
        cnf.append([])
        return

    agree_t_lits = []
    for i in differing:
        agree_t_lits.append(h1_vars[i] if W_t[i] == 1 else -h1_vars[i])

    bound = (d + 1 + 1) // 2 

    sub = CardEnc.atleast(lits=agree_t_lits, bound=bound, vpool=vpool,
                          encoding=EncType.sortnetwrk)
    cnf.extend(sub.clauses)


def encode_neuron(cnf, vpool, in_lits, t, flip, out_var, fan_in):
    if t <= 0:
        cnf.append([out_var if not flip else -out_var])
        return
    if t > fan_in:
        cnf.append([-out_var if not flip else out_var])
        return

    # Polarity flip for smaller Totalizer tree
    if t > fan_in // 2:
        # popcount(in_lits) >= t  is equivalent to  popcount(~in_lits) <= fan_in - t
        # which means NOT (popcount(~in_lits) >= fan_in - t + 1)
        k = fan_in - t
        neg_lits = [-lit for lit in in_lits]
        
        tot = ITotalizer(lits=neg_lits, ubound=k + 1, top_id=vpool.top)
        cnf.extend(tot.cnf.clauses)
        vpool.top = tot.top_id
        
        geq_k_plus_1_lit = tot.rhs[k] # Index k corresponds to bound k+1
        
        # out_var <-> NOT geq_k_plus_1_lit
        if not flip:
            cnf.append([-out_var, -geq_k_plus_1_lit])
            cnf.append([out_var, geq_k_plus_1_lit])
        else:
            cnf.append([-out_var, geq_k_plus_1_lit])
            cnf.append([out_var, -geq_k_plus_1_lit])
            
    else:
        # Standard encoding
        tot = ITotalizer(lits=in_lits, ubound=t, top_id=vpool.top)
        cnf.extend(tot.cnf.clauses)
        vpool.top = tot.top_id
        
        geq_t_lit = tot.rhs[t - 1]
        
        # out_var <-> geq_t_lit
        if not flip:
            cnf.append([-out_var, geq_t_lit])
            cnf.append([out_var, -geq_t_lit])
        else:
            cnf.append([-out_var, -geq_t_lit])
            cnf.append([out_var, geq_t_lit])