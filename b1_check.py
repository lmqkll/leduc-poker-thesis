"""B1: serial and 1/2/4 workers must give element-identical fitness, and we
also want the real wall-clock cost of creating a Pool per generation."""
import time

import numpy as np

import leduc_core as core
import leduc_evolution as ev


def main():
    c = core.CONDITION_BY_NAME["M1"]
    g = np.random.default_rng(5)
    pop = [core.TabularBot(c.memory_level, c.window, rng=g) for _ in range(12)]
    opps = pop[:3]
    hands = 200

    t0 = time.time()
    ref = ev.evaluate_population_serial(pop, opps, hands, np.random.default_rng(77))
    serial_time = time.time() - t0
    print(f"serial      {np.array2string(ref[:3], precision=5)}  {serial_time:.2f}s")

    for n in (1, 2, 4):
        t0 = time.time()
        got = ev.evaluate_population_parallel(
            pop, opps, hands, np.random.default_rng(77), n_workers=n)
        dt = time.time() - t0
        print(f"{n} worker(s) {np.array2string(got[:3], precision=5)}  "
              f"identical={np.array_equal(ref, got)}  {dt:.2f}s  "
              f"({dt/serial_time:.1f}x serial)")

    # How much of the parallel time is Pool creation rather than work?
    t0 = time.time()
    ev.evaluate_population_parallel(pop, opps, 1, np.random.default_rng(77), n_workers=4)
    print(f"\nPool of 4 with ~zero work: {time.time()-t0:.2f}s  <- paid EVERY generation")


if __name__ == "__main__":
    main()
