import numpy as np
import matplotlib.pyplot as plt

##############################################################################################################################################################

def sim_paths(s0, mu, sigma, yrs, n, days=252):
    t_steps = int(yrs * days)
    dt = 1 / days

    drift = (mu - 0.5 * sigma**2) * dt
    vol = sigma * np.sqrt(dt)

    paths = np.zeros((n, t_steps + 1))
    paths[:, 0] = s0

    rng = np.random.default_rng()
    shock = rng.normal(size=(n, t_steps))

    for t in range(1, t_steps + 1):
        paths[:, t] = paths[:, t - 1] * np.exp(drift + vol * shock[:, t - 1])

    return paths
    ##############################################################################################################################################################

if __name__ == "__main__":
    print("--- Stock Simulation Inputs ---")
    s0 = float(input("Initial price ($): "))
    mu = float(input("Expected annual return (decimal): "))
    sigma = float(input("Annual volatility (decimal): "))
    yrs = float(input("Time horizon in years: "))
    n = int(input("Number of paths: "))

    days = 252
    t_steps = int(yrs * days)
    x = np.arange(t_steps + 1)

    paths = sim_paths(s0, mu, sigma, yrs, n, days)
    
    ##############################################################################################################################################################

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.set_xlim(0, t_steps)
    ax.set_ylim(np.min(paths) * 0.9, np.max(paths) * 1.1)
    ax.set_title(f"Stock Price Simulation ({n} Paths)")
    ax.set_xlabel("Trading Days")
    ax.set_ylabel("Price ($)")
    ax.grid(True, alpha=0.3)

    ax.plot(x, paths.T, color="blue", alpha=0.4, lw=1)

    avg = np.mean(paths, axis=0)
    std = np.std(paths, axis=0)
    ax.fill_between(x, avg - 2 * std, avg + 2 * std, color="green", alpha=0.15, label="Mean ± 2σ",)
        

    ax.plot(x, np.median(paths, axis=0), "r--", lw=2, label="Median")

    h, l = ax.get_legend_handles_labels()
    ax.legend(dict(zip(l, h)).values(), dict(zip(l, h)).keys(), loc="upper left")

    plt.show()
    ##############################################################################################################################################################
    # Variable Reference Table:
# | Variable | Type    | Description                                                 |
# |----------|---------|-------------------------------------------------------------|
# | s0       | float   | Starting asset price at day zero                            |
# | mu       | float   | Expected annualized growth rate (drift term)                |
# | sigma    | float   | Expected annualized asset volatility (risk term)            |
# | yrs      | float   | Total length of simulation window expressed in years        |
# | n        | int     | Total count of random scenarios/paths generated             |
# | days     | int     | Standard institutional trading sessions per year (252)      |
# | t_steps  | int     | Total count of matrix day steps calculated over horizon     |
# | dt       | float   | Micro delta step increment size calculation (1 / 252)       |
# | drift    | float   | Computed continuous daily asset direction shift             |
# | vol      | float   | Computed continuous random volatility scaling factor        |
# | paths    | ndarray | Final matrix store containing simulated rows and columns    |
# | shock    | ndarray | Matrix store holding randomly generated normal offsets      |
# | x        | ndarray | Linear integer baseline sequencing range for graphing axes  |
