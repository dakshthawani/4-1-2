import numpy as np
import matplotlib.pyplot as plt
import yfinance as yf
from arch import arch_model
from sklearn.metrics import mean_squared_error, r2_score
import plotly.graph_objects as go

# Parameter bounds for transformations
param_bounds = {
    "phi": (0.7, 0.999),  # Stationarity
    "sigma_eta": (1e-4, 1.0),  # Positive
    "beta": (0.7, 0.999),  # Stationarity
    "sigma_mu": (1e-4, 1.0),  # Positive
    "lambda_0": (1e-4, 0.5),  # Positive
    "lambda_1": (1e-4, 0.5),  # Positive
    "sigma_y": (1e-4, 10.0),  # Positive
    # mu, alpha, mu_y, rho are unconstrained for simplicity
}

# Define actual model parameters (for simulation)
params = {
    "mu": 0.0,
    "phi": 0.98,
    "sigma_eta": 0.2,
    "alpha": 0.0,
    "beta": 0.95,
    "sigma_mu": 0.1,
    "rho": 0.0,
    "lambda_0": 0.01,
    "lambda_1": 0.01,
    "mu_y": 0.0,
    "sigma_y": 1.0,
}

def logit(x, a, b):
    x = np.clip(x, a + 1e-8, b - 1e-8)
    return np.log((x - a) / (b - x))

def inv_logit(y, a, b):
    return a + (b - a) / (1 + np.exp(-y))

def log_transform(x):
    return np.log(np.maximum(x, 1e-8))

def inv_log_transform(y):
    return np.exp(y)

def transform_params(params):
    tparams = params.copy()
    for k, (a, b) in param_bounds.items():
        tparams[k] = logit(params[k], a, b)
    for k in ["sigma_eta", "sigma_mu", "lambda_0", "lambda_1", "sigma_y"]:
        tparams[k] = log_transform(params[k])
    return tparams

def inv_transform_params(tparams):
    params = tparams.copy()
    for k, (a, b) in param_bounds.items():
        params[k] = inv_logit(tparams[k], a, b)
    for k in ["sigma_eta", "sigma_mu", "lambda_0", "lambda_1", "sigma_y"]:
        params[k] = inv_log_transform(tparams[k])
    return params

def liu_west_update(param_particles, a=0.98):
    mean = np.mean(param_particles, axis=0)
    var = np.var(param_particles, axis=0)
    N = param_particles.shape[0]
    new_particles = np.zeros_like(param_particles)
    for i in range(N):
        shrunk = a * param_particles[i] + (1 - a) * mean
        noise = np.random.normal(0, np.sqrt((1 - a ** 2) * var))
        new_particles[i] = shrunk + noise
    return new_particles

def residual_resample(weights):
    N = len(weights)
    indexes = np.zeros(N, 'i')
    num_copies = (N * weights).astype(int)
    k = 0
    for i in range(N):
        for _ in range(num_copies[i]):
            indexes[k] = i
            k += 1
    residual = weights - num_copies / float(N)
    residual /= residual.sum()
    num_residual = N - k
    if num_residual > 0:
        residual_indexes = np.random.choice(N, size=num_residual, p=residual)
        indexes[k:] = residual_indexes
    return indexes

def mcmc_move(particle, y_t, proposal_scales):
    prop_particle = {k: v for k, v in particle.items()}
    prop_particle["v"] += np.random.normal(0, proposal_scales["v"])
    prop_particle["mu_t"] += np.random.normal(0, proposal_scales["mu_t"])
    y_pred_old = particle["mu_t"] + np.exp(particle["v"] / 2)
    y_pred_new = prop_particle["mu_t"] + np.exp(prop_particle["v"] / 2)
    loglike_old = -0.5 * (y_t - y_pred_old) ** 2
    loglike_new = -0.5 * (y_t - y_pred_new) ** 2
    accept_prob = np.exp(loglike_new - loglike_old)
    if np.random.rand() < accept_prob:
        return prop_particle
    else:
        return particle

def smc_liu_west(y, T, params, N_particles=1000, a=0.98, mcmc_steps=5):
    param_keys = list(params.keys())
    param_particles = []
    for _ in range(N_particles):
        p = {}
        for k in param_keys:
            if k in param_bounds:
                a_, b_ = param_bounds[k]
                p[k] = np.random.uniform(a_, b_)
            else:
                p[k] = params[k]
        param_particles.append(transform_params(p))
    param_particles = np.array([list(p.values()) for p in param_particles])
    state_particles = []
    for i in range(N_particles):
        p = inv_transform_params(dict(zip(param_keys, param_particles[i])))
        state_particles.append({
            "v": np.random.normal(p["mu"], p["sigma_eta"]),
            "mu_t": np.random.normal(p["alpha"], p["sigma_mu"]),
        })
    weights = np.ones(N_particles) / N_particles
    log_vols = []
    mu_t_means = []
    v_means = []
    proposal_scales = {
        "v": 0.1,
        "mu_t": 0.1,
    }
    for t in range(1, T):
        param_particles = liu_west_update(param_particles, a=a)
        for i in range(N_particles):
            p = inv_transform_params(dict(zip(param_keys, param_particles[i])))
            state_particles[i]["v"] = (
                    p["mu"] + p["phi"] * state_particles[i]["v"] + p["sigma_eta"] * np.random.normal()
            )
            state_particles[i]["mu_t"] = (
                    p["alpha"] + p["beta"] * state_particles[i]["mu_t"] + p["sigma_mu"] * np.random.normal()
            )
        y_pred = [state_particles[i]["mu_t"] + np.exp(state_particles[i]["v"] / 2) for i in range(N_particles)]
        likelihoods = np.exp(-0.5 * ((y[t] - np.array(y_pred)) ** 2))
        weights *= likelihoods
        weights += 1e-300
        weights /= np.sum(weights)
        idx = residual_resample(weights)
        state_particles = [state_particles[i].copy() for i in idx]
        param_particles = param_particles[idx]
        weights = np.ones(N_particles) / N_particles
        for i in range(N_particles):
            for _ in range(mcmc_steps):
                state_particles[i] = mcmc_move(state_particles[i], y[t], proposal_scales)
        log_vols.append(np.mean([p["v"] for p in state_particles]))
        mu_t_means.append(np.mean([p["mu_t"] for p in state_particles]))
        v_means.append(np.mean([p["v"] for p in state_particles]))
    return np.array(log_vols), np.array(mu_t_means), np.array(v_means)

def detect_jumps_standardized_residual(y, mu_t_means, v_means, threshold=3.0):
    sigma_t = np.exp(np.array(v_means) / 2)
    standardized_residuals = (y[1:] - np.array(mu_t_means)) / sigma_t
    jumps = np.abs(standardized_residuals) > threshold
    return jumps.astype(int).reshape(-1), standardized_residuals

def simulate_data(T, params):
    np.random.seed(42)
    mu, phi, sigma_eta = params["mu"], params["phi"], params["sigma_eta"]
    alpha, beta, sigma_mu = params["alpha"], params["beta"], params["sigma_mu"]
    rho, lambda_0, lambda_1, mu_y, sigma_y = (
        params["rho"],
        params["lambda_0"],
        params["lambda_1"],
        params["mu_y"],
        params["sigma_y"],
    )
    y = np.zeros(T)
    v = np.zeros(T)
    mu_t = np.zeros(T)
    J = np.zeros(T)
    kappa = np.zeros(T)
    v[0] = np.random.normal(mu, sigma_eta / (1 - phi ** 2) ** 0.5)
    mu_t[0] = np.random.normal(alpha, sigma_mu / (1 - beta ** 2) ** 0.5)
    for t in range(1, T):
        v[t] = mu + phi * v[t - 1] + sigma_eta * np.random.normal()
        mu_t[t] = alpha + beta * mu_t[t - 1] + sigma_mu * np.random.normal()
        lambda_t = lambda_0 + lambda_1 * np.exp(v[t - 1])
        J[t] = np.random.binomial(1, min(lambda_t, 1))
        kappa[t] = J[t] * np.random.normal(mu_y, sigma_y)
        y[t] = mu_t[t] + np.exp(v[t] / 2) * np.random.normal() + kappa[t]
    return y, v, mu_t, J, kappa

def benchmark_garch(y):
    garch_model = arch_model(y, vol="Garch", p=1, q=1)
    garch_fitted = garch_model.fit(disp="off")
    return garch_fitted, garch_fitted.conditional_volatility

def benchmark_egarch(y):
    egarch_model = arch_model(y, vol="EGARCH", p=1, q=1)
    egarch_fitted = egarch_model.fit(disp="off")
    return egarch_fitted, egarch_fitted.conditional_volatility

def calculate_mse(actual, predicted):
    return mean_squared_error(actual, predicted)

def calculate_aic_bic(model):
    aic = model.aic
    bic = model.bic
    return aic, bic

def calculate_hit_rate(J, predicted_vol):
    hit_rate = np.mean((J == 1) & (predicted_vol > 0))
    return hit_rate

def calculate_r_squared(y_true, y_pred):
    r2 = r2_score(y_true, y_pred)
    n = len(y_true)
    k = 1
    adjusted_r2 = 1 - (1 - r2) * (n - 1) / (n - k - 1)
    return r2, adjusted_r2

def calculate_sharpe_ratio(returns, volatility):
    excess_returns = returns - np.mean(returns)
    return np.mean(excess_returns) / np.std(excess_returns)

def plot_interactive_results(y, log_vols, vol_garch, vol_egarch, J):
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=np.arange(len(y)), y=y, mode="lines", name="Observed Returns"))
    fig.add_trace(go.Scatter(x=np.arange(len(log_vols)), y=np.exp(log_vols/2), mode="lines", name="SMC Volatility"))
    fig.add_trace(go.Scatter(x=np.arange(len(vol_garch)), y=vol_garch, mode="lines", name="GARCH Volatility"))
    fig.add_trace(go.Scatter(x=np.arange(len(vol_egarch)), y=vol_egarch, mode="lines", name="EGARCH Volatility"))
    fig.add_trace(go.Scatter(x=np.arange(len(J)), y=J, mode="markers", name="Detected Jumps"))
    fig.update_layout(title="Volatility and Jumps", xaxis_title="Time", yaxis_title="Value")
    fig.show()
    fig.write_html("interactive_results.html")

def plot_volatility_heatmap(vol_garch, vol_egarch):
    vol_diff = np.abs(np.array(vol_garch) - np.array(vol_egarch))
    fig = go.Figure(data=go.Heatmap(
        z=[vol_diff],
        colorscale='Viridis',
        colorbar=dict(title="Volatility Difference"),
        showscale=True
    ))
    fig.update_layout(
        title="Volatility Difference Heatmap (GARCH vs EGARCH)",
        xaxis_title="Time",
        yaxis_title="Volatility Levels",
        xaxis=dict(tickmode='linear', tick0=0, dtick=200),
        yaxis=dict(tickmode='array', tickvals=[0], ticktext=["Volatility Diff"]),
    )
    fig.show()
    fig.write_html("volatility_heatmap.html")

def handle_nans(data, fill_value=0):
    data = np.nan_to_num(data, nan=fill_value)
    return data

def plot_results(y, log_vols, vol_garch, vol_egarch, J, filename):
    plt.figure(figsize=(15, 12))

    t_full = np.arange(len(y))
    t_smc = np.arange(1, len(log_vols) + 1)

    plt.subplot(5, 1, 1)
    plt.plot(t_full, y, label="Observed Returns", color='blue')
    plt.title("Observed Returns")
    plt.xlabel("Time")
    plt.ylabel("Returns")
    plt.legend(loc="upper right")

    plt.subplot(5, 1, 2)
    plt.plot(t_smc, np.exp(log_vols/2), label="SMC Volatility", color='red')
    plt.title("SMC Estimated Volatility")
    plt.xlabel("Time")
    plt.ylabel("Volatility")
    plt.legend(loc="upper right")

    plt.subplot(5, 1, 3)
    plt.plot(t_full, vol_garch, label="GARCH Volatility", color="orange")
    plt.title("GARCH Estimated Volatility")
    plt.xlabel("Time")
    plt.ylabel("Volatility")
    plt.legend(loc="upper right")

    plt.subplot(5, 1, 4)
    plt.plot(t_full, vol_egarch, label="EGARCH Volatility", color="green")
    plt.title("EGARCH Estimated Volatility")
    plt.xlabel("Time")
    plt.ylabel("Volatility")
    plt.legend(loc="upper right")

    plt.subplot(5, 1, 5)
    if len(J) != len(t_full):
        print(f"Length mismatch: t_full={len(t_full)}, J={len(J)}. Fixing...")
        assert J.ndim == 1, f"J must be 1D, got shape {J.shape}"
        if len(J) > len(t_full):
            J = J[:len(t_full)]
        else:
            J = np.pad(J, (0, len(t_full) - len(J)), 'constant')
    markerline, stemlines, baseline = plt.stem(t_full, J, linefmt='r-', markerfmt='ro', basefmt='k-')
    plt.title("Detected Jumps (1=Jump, 0=No Jump)")
    plt.xlabel("Time")
    plt.ylabel("Jumps")
    plt.ylim(-0.1, 1.1)
    plt.legend(["Detected Jumps"], loc="upper right")

    plt.tight_layout()
    plt.savefig(filename)
    plt.show()
    plt.close()

if __name__ == "__main__":
    T = 1000
    N_PARTICLES = 300
    y, v, mu_t, J, kappa = simulate_data(T, params)
    log_vols_est, mu_t_means, v_means = smc_liu_west(y, T, params, N_particles=N_PARTICLES)

    print(f"Simulated: len(y)={len(y)}, len(mu_t_means)={len(mu_t_means)}, len(v_means)={len(v_means)}")

    garch_fitted, vol_garch = benchmark_garch(y)
    egarch_fitted, vol_egarch = benchmark_egarch(y)

    vol_garch = handle_nans(vol_garch)
    vol_egarch = handle_nans(vol_egarch)

    # Jump detection
    J_detected, std_resid_sim = detect_jumps_standardized_residual(y, mu_t_means, v_means, threshold=3.0)
    print(f"Simulated: J_detected.shape before pad: {J_detected.shape}")
    J_detected = np.concatenate(([0], J_detected))
    print(f"Simulated: J_detected.shape after pad: {J_detected.shape}")
    assert J_detected.shape == y.shape, f"J_detected and y must have same shape, got {J_detected.shape} and {y.shape}"

    # Plot standardized residuals for simulated data
    plt.figure(figsize=(15,4))
    plt.plot(std_resid_sim, label='Standardized Residuals (Sim)')
    plt.axhline(3.0, color='red', linestyle='--', label='Threshold')
    plt.axhline(-3.0, color='red', linestyle='--')
    plt.legend()
    plt.title('Simulated Standardized Residuals and Jump Threshold')
    plt.show()
    print("Simulated: Number of jumps detected:", np.sum(J_detected))

    mse_garch = calculate_mse(y, vol_garch)
    mse_egarch = calculate_mse(y, vol_egarch)

    aic_garch, bic_garch = calculate_aic_bic(garch_fitted)
    aic_egarch, bic_egarch = calculate_aic_bic(egarch_fitted)

    print(f"MSE between SMC and GARCH: {mse_garch}")
    print(f"MSE between SMC and EGARCH: {mse_egarch}")
    print(f"AIC for GARCH: {aic_garch}, BIC for GARCH: {bic_garch}")
    print(f"AIC for EGARCH: {aic_egarch}, BIC for EGARCH: {bic_egarch}")

    hit_rate = calculate_hit_rate(J, vol_garch)
    print(f"Hit Rate: {hit_rate}")

    sharpe_ratio = calculate_sharpe_ratio(y, vol_garch)
    print(f"Sharpe Ratio: {sharpe_ratio}")

    r2, adj_r2 = calculate_r_squared(y, vol_garch)
    print(f"R-Squared: {r2}, Adjusted R-Squared: {adj_r2}")

    plot_results(y, log_vols_est, vol_garch, vol_egarch, J_detected, "simulated_results_plot.png")
    plot_interactive_results(y, log_vols_est, vol_garch, vol_egarch, J_detected)
    plot_volatility_heatmap(vol_garch, vol_egarch)

    # Download real data
    data = yf.download("^GSPC", start="2010-01-01", end="2020-01-01")
    if data.empty:
        print("Failed to download data for ^GSPC. Please check your internet connection or try again later.")
    else:
        returns = np.log(data["Close"] / data["Close"].shift(1)).dropna()
        y_real = 100 * returns.to_numpy().reshape(-1)
        print(f"After flatten: y_real.shape={y_real.shape}")
        T_real = len(y_real)

        # Use much higher volatility for real data SMC
        params_real = params.copy()
        params_real["sigma_eta"] = 200.0
        params_real["sigma_mu"] = 100.0

        N_PARTICLES_real = 1500
        log_vols_real, mu_t_means_real, v_means_real = smc_liu_west(
            y_real, T_real, params_real, N_particles=N_PARTICLES_real, a=0.90
        )
        mu_t_means_real = np.asarray(mu_t_means_real).flatten()
        v_means_real = np.asarray(v_means_real).flatten()
        print(
            f"Real: len(y_real)={len(y_real)}, len(mu_t_means_real)={len(mu_t_means_real)}, len(v_means_real)={len(v_means_real)}")

        garch_fitted_real, vol_garch_real = benchmark_garch(y_real)
        egarch_fitted_real, vol_egarch_real = benchmark_egarch(y_real)

        print(
            f"Before jump detection: y_real.shape={y_real.shape}, mu_t_means_real.shape={mu_t_means_real.shape}, v_means_real.shape={v_means_real.shape}")

        # --- Robust Jump Detection: Quantile-based and Std-based ---
        # Standardized residuals (using SMC volatility)
        standardized_residuals = (y_real[1:] - mu_t_means_real) / np.exp(v_means_real / 2)

        # Quantile-based threshold (top 1%)
        quantile_threshold = np.quantile(np.abs(standardized_residuals), 0.99)
        J_real_quantile = (np.abs(standardized_residuals) > quantile_threshold).astype(int)
        J_real_quantile = np.concatenate(([0], J_real_quantile))
        print(f"Quantile-based threshold: {quantile_threshold}")
        print(f"Number of jumps detected (quantile): {np.sum(J_real_quantile)}")

        # Std-based threshold (classic)
        std_resid = np.std(standardized_residuals)
        threshold = 3.0 * std_resid
        J_real_std = (np.abs(standardized_residuals) > threshold).astype(int)
        J_real_std = np.concatenate(([0], J_real_std))
        print(f"Std-based threshold: {threshold}")
        print(f"Number of jumps detected (std-based): {np.sum(J_real_std)}")

        # Plot for visual inspection
        plt.figure(figsize=(15, 4))
        plt.plot(standardized_residuals, label='Standardized Residuals')
        plt.axhline(quantile_threshold, color='red', linestyle='--', label='Quantile Threshold')
        plt.axhline(-quantile_threshold, color='red', linestyle='--')
        plt.axhline(threshold, color='green', linestyle='--', label='Std Threshold')
        plt.axhline(-threshold, color='green', linestyle='--')
        plt.legend()
        plt.title('Standardized Residuals and Jump Thresholds')
        plt.show()

        # Plot SMC vs GARCH volatility for real data
        plt.figure(figsize=(15, 4))
        plt.plot(np.exp(log_vols_real / 2), label="SMC Volatility")
        plt.plot(vol_garch_real, label="GARCH Volatility")
        plt.legend()
        plt.title("SMC vs GARCH Volatility (Real Data)")
        plt.show()

        # Print volatility stats
        print("SMC volatility stats: min", np.min(np.exp(log_vols_real / 2)),
              "max", np.max(np.exp(log_vols_real / 2)),
              "mean", np.mean(np.exp(log_vols_real / 2)),
              "std", np.std(np.exp(log_vols_real / 2)))
        print("GARCH volatility stats: min", np.min(vol_garch_real),
              "max", np.max(vol_garch_real),
              "mean", np.mean(vol_garch_real),
              "std", np.std(vol_garch_real))

        # Plot histogram of standardized residuals
        plt.figure(figsize=(10, 4))
        plt.hist(standardized_residuals, bins=100)
        plt.title("Histogram of Standardized Residuals (Real Data)")
        plt.show()

        print("Real: Standardized residuals stats: min", np.min(standardized_residuals),
              "max", np.max(standardized_residuals),
              "mean", np.mean(standardized_residuals),
              "std", np.std(standardized_residuals))

        # (Optional sanity check) Use GARCH volatility for jump detection
        sigma_t_garch = vol_garch_real[1:]
        std_resid_garch = (y_real[1:] - mu_t_means_real) / sigma_t_garch
        jumps_garch = np.abs(std_resid_garch) > 3.0
        print("GARCH-based: Number of jumps detected:", np.sum(jumps_garch))
        print("GARCH-based: std of standardized residuals:", np.std(std_resid_garch))

        # Plot results using quantile-based jumps (or std-based as you prefer)
        plot_results(y_real, log_vols_real, vol_garch_real, vol_egarch_real, J_real_quantile,
                     "real_results_plot_quantile.png")
        plot_results(y_real, log_vols_real, vol_garch_real, vol_egarch_real, J_real_std, "real_results_plot_std.png")

        mse_garch_real = calculate_mse(y_real, vol_garch_real)
        mse_egarch_real = calculate_mse(y_real, vol_egarch_real)

        print(f"MSE between SMC and GARCH (S&P 500): {mse_garch_real}")
        print(f"MSE between SMC and EGARCH (S&P 500): {mse_egarch_real}")
        print("SMC volatility mean:", np.mean(np.exp(log_vols_real / 2)))
        print("GARCH volatility mean:", np.mean(vol_garch_real))