import time
import threading
import numpy as np
from pysat.solvers import Glucose4
from pysat.formula import CNF

from .encode import encode_base_network, encode_single_comparison


def decode_adversarial(model, x_vars):
    """Convert a SAT model (list of signed ints) into x' in {-1, +1}^n."""
    assignment = {abs(lit): (lit > 0) for lit in model}
    x_adv = np.array([1 if assignment.get(v, False) else -1 for v in x_vars],
                     dtype=int)
    return x_adv


def verify_cegar(bnn, x_orig, epsilon, target_class, true_class, time_limit=None):
    """
    Run a single verification query using Counter-Example Guided Abstraction Refinement.
    """
    t0_global = time.perf_counter()  # Track absolute start time for Python checks
    cnf, vpool, x_vars, h1_vars = encode_base_network(bnn, x_orig, epsilon)
    encode_time = time.perf_counter() - t0_global

    solver = Glucose4(bootstrap_with=cnf.clauses)
    total_clauses = len(cnf.clauses)
    added_constraints = set()

    def add_adversary_constraint(adv_class):
        nonlocal total_clauses
        if adv_class in added_constraints:
            return
        print(f"    [CEGAR] Adding constraint Target({target_class}) > Class({adv_class})")
        sub_cnf = CNF()
        encode_single_comparison(sub_cnf, vpool, h1_vars, bnn, target_class, adv_class)
        for clause in sub_cnf.clauses:
            solver.add_clause(clause)
        total_clauses += len(sub_cnf.clauses)
        added_constraints.add(adv_class)

    add_adversary_constraint(true_class)

    timer = None
    if time_limit is not None:
        timer = threading.Timer(time_limit, solver.interrupt)
        timer.start()

    total_solve_time = 0.0
    cegar_iters = 0
    verdict = 'TIMEOUT'
    x_adv_final = None
    hamming_final = None

    try:
        while True:
            # Python-native timeout check to catch race conditions
            if time_limit is not None and (time.perf_counter() - t0_global) > time_limit:
                verdict = 'TIMEOUT'
                break

            t0_solve = time.perf_counter()
            sat = solver.solve_limited(expect_interrupt=(time_limit is not None))
            total_solve_time += (time.perf_counter() - t0_solve)
            cegar_iters += 1

            if sat is None:
                verdict = 'TIMEOUT'
                break
            elif not sat:
                verdict = 'UNSAT'
                break
            else:
                model = solver.get_model()
                x_adv = decode_adversarial(model, x_vars)
                predicted = bnn.forward(x_adv)

                if predicted == target_class:
                    verdict = 'SAT'
                    x_adv_final = x_adv.tolist()
                    hamming_final = int(np.sum(x_adv != x_orig))
                    break
                else:
                    add_adversary_constraint(predicted)
    finally:
        # Guarantee resources are freed even if an exception occurs
        if timer is not None:
            timer.cancel()
        solver.delete()

    result = {
        'verdict': verdict,
        'solve_time': total_solve_time,
        'encode_time': encode_time,
        'n_vars': vpool.top,
        'n_clauses': total_clauses,
        'epsilon': epsilon,
        'target_class': int(target_class),
        'cegar_iterations': cegar_iters,
        'added_classes': list(added_constraints),
        'x_adv': x_adv_final,
        'hamming': hamming_final,
    }

    return result