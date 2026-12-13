"""Structured topic definitions (Topics 12-27: Calculus, GD, Evaluation, SVD, MC, Entropy) using frozen data."""

from __future__ import annotations

from typing import Any
import numpy as np
import pandas as pd


def get_part2_topics(
    df: pd.DataFrame,
    fm: dict[str, Any],
    diag: dict[str, Any],
    comp: pd.DataFrame,
    hist: pd.DataFrame,
    test_preds: pd.DataFrame,
) -> list[dict[str, Any]]:
    """Build detailed 10-part educational records for Topics 12 through 27."""
    train = df[df["split"] == "train"].reset_index(drop=True)
    m_g, m_w = fm["standardization"]["means"]
    s_g, s_w = fm["standardization"]["standard_deviations"]
    sc = np.array(fm["standardized_coefficients"], dtype=np.float64)
    tm = fm["test_metrics"]

    # First 3 test predictions for concrete MSE / Residual / R2 examples
    tp3 = test_preds.iloc[:3]
    y3 = tp3["actual_speed"].to_numpy(dtype=np.float64)
    yh3 = tp3["predicted_speed"].to_numpy(dtype=np.float64)
    e3 = tp3["residual"].to_numpy(dtype=np.float64)
    ids_t3 = tp3["observation_id"].tolist()
    mse3 = float(np.mean(e3**2))

    # Row 0 gradient at beta=0 step-by-step
    row0 = train.iloc[0]
    z0_g = (float(row0["road_gradient"]) - m_g) / s_g
    z0_w = (float(row0["rider_weight"]) - m_w) / s_w
    y0 = float(row0["average_speed"])

    # Training history slices from CSV
    bgd_h = hist[hist["Model"] == "Batch GD"]["Training_MSE"].to_numpy(dtype=np.float64)
    sgd_h = hist[hist["Model"] == "SGD"]["Training_MSE"].to_numpy(dtype=np.float64)
    mbgd_h = hist[hist["Model"] == "Mini-batch GD"]["Training_MSE"].to_numpy(dtype=np.float64)

    gd_sum = diag["gd_convergence_summary"]
    svd_v = diag["svd_verification"]
    svals = svd_v["singular_values"]
    energy = np.array(svals) ** 2
    cum_ret = np.cumsum(energy) / np.sum(energy)
    res_d = diag["residual_analysis_test"]
    mc = diag["monte_carlo_coefficient_uncertainty"]
    ig_g = diag["training_bivariate_summary"]["information_gain_on_target"]["road_gradient"]
    ig_w = diag["training_bivariate_summary"]["information_gain_on_target"]["rider_weight"]

    comp_map = {r["Model"]: r for _, r in comp.iterrows()}

    return [
        {
            "id": 12,
            "category": "3. Calculus & Gradient Descent Optimization",
            "title": "Mean Squared Error (MSE) Loss Function",
            "definition": "Mean Squared Error averages the squared difference between true speeds and predicted speeds, smoothly penalizing larger errors quadratically.",
            "why_used": "MSE serves as both the convex objective minimized during training and our squared-unit evaluation benchmark across solvers.",
            "formula": r"\text{MSE}(\beta) = \frac{1}{n}\sum_{i=1}^{n} (y_i - \hat{y}_i)^2 = \frac{1}{n}\|X\beta - y\|_2^2",
            "symbols": [
                ("MSE(β)", "Mean squared prediction error in (km/h)²"),
                ("yᵢ, ŷᵢ", "Observed true speed and linear prediction for observation i"),
                ("n", "Sample count (840 train or 160 test)"),
            ],
            "numpy_code": (
                "def mean_squared_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:\n"
                "    return float(np.mean((y_true - y_pred) ** 2))"
            ),
            "step_example": (
                f"For the first 3 test rides ({ids_t3[0]}: err={e3[0]:+.4f}, {ids_t3[1]} [extreme climb]: err={e3[1]:+.4f}, "
                f"{ids_t3[2]}: err={e3[2]:+.4f} km/h): squared errors = [{e3[0]**2:.2f}, {e3[1]**2:.2f}, {e3[2]**2:.2f}] -> "
                f"MSE = ({e3[0]**2:.2f} + {e3[1]**2:.2f} + {e3[2]**2:.2f}) / 3 = {mse3:.4f} (km/h)²."
            ),
            "actual_result": (
                f"Final Normal Equation: Train MSE = {comp_map['Normal Equation']['Train_MSE']:.6f}, "
                f"Test MSE = {tm['MSE']:.6f} (km/h)² across 160 real holdout rides."
            ),
            "interpretation": "Note how one steep climb residual (+17.93 km/h on OBS_0005) squares to 321.50 (km/h)², dominating MSE disproportionately compared with MAE.",
            "viva_script": "MSE measures average squared prediction residual. Squaring makes MSE strictly convex and differentiable so Gradient Descent always sees one unique bowl bottom, though outliers heavily weigh the squared total.",
            "qa": [
                ("Why minimize MSE instead of Mean Absolute Error (MAE) in Normal Equation?", "Squared L2 loss is smooth and yields closed-form linear equations XᵀXβ = Xᵀy, whereas MAE has a non-differentiable corner at zero."),
            ],
        },
        {
            "id": 13,
            "category": "3. Calculus & Gradient Descent Optimization",
            "title": "Partial Derivatives & Loss Gradient",
            "definition": "The partial derivative ∂MSE/∂βⱼ measures the instantaneous slope of the loss surface along parameter axis j; stacking all p+1 partials forms the gradient vector ∇MSE(β).",
            "why_used": "The negative gradient -∇MSE points downhill toward lower training error, driving Batch GD, SGD, and Mini-batch GD weight updates.",
            "formula": r"\frac{\partial \text{MSE}}{\partial \beta_j} = \frac{2}{n}\sum_{i=1}^{n} (x_i^T \beta - y_i)\,x_{ij}, \qquad \nabla_\beta \text{MSE} = \frac{2}{n} X^T (X\beta - y)",
            "symbols": [
                ("∇_β MSE", "Gradient column vector of length 3 pointing uphill along steepest MSE increase"),
                ("xᵢᵀβ − yᵢ", "Signed model error (ŷᵢ − yᵢ) for ride i"),
                ("xᵢⱼ", "Feature value (1, z_grad, or z_weight) multiplying parameter j"),
            ],
            "numpy_code": (
                "errors = (X @ beta) - y\n"
                "gradients = (2.0 / n_samples) * (X.T @ errors)"
            ),
            "step_example": (
                f"Starting at initial β = [0, 0, 0] on ride 1 ({row0['observation_id']}: y₁={y0:.4f}, z₁=[1, {z0_g:+.4f}, {z0_w:+.4f}]): "
                f"error = 0 - {y0:.4f} = -{y0:.4f}. Its per-sample partial vector is 2*(-{y0:.4f})*z₁ = [{-2*y0:.4f}, {-2*y0*z0_g:+.4f}, {-2*y0*z0_w:+.4f}]."
            ),
            "actual_result": "Across all 840 training rows at β=0, notebook central-difference check verifies analytical ∇MSE matches finite differences within 1.053e-07; at β̂, ||∇MSE(β̂)||∞ = 9.406e-15.",
            "interpretation": "At the converged Normal Equation parameters, all three partial derivatives vanish to ~10⁻¹⁵, proving we sit cleanly at the zero-gradient global minimum.",
            "viva_script": "Differentiating MSE by chain rule gives (2/n) Xᵀ(Xβ - y). Moving opposite that gradient shrinks training error step by step until partial derivatives reach zero at the Normal Equation solution.",
            "qa": [
                ("Why did training MSE start at 788.07 (and initial β=[0,0,0] decay steeply)?", "At β=0 every predicted speed is 0 km/h against ~29.75 km/h actual speeds, creating large negative error and steep gradient magnitude ~59.5 along the intercept axis."),
            ],
        },
        {
            "id": 14,
            "category": "3. Calculus & Gradient Descent Optimization",
            "title": "Gradient Descent (General Principle)",
            "definition": "Gradient Descent is an iterative first-order optimization method that updates parameters opposite the gradient of MSE until reaching a minimum.",
            "why_used": "While 3 features solve directly via Normal Equation, implementing iterative Gradient Descent verifies optimization convexity and teaches scalable training mechanics for large high-dimensional models.",
            "formula": r"\beta^{(t+1)} = \beta^{(t)} - \eta \, \nabla_\beta \text{MSE}(\beta^{(t)})",
            "symbols": [
                ("β^(t)", "Parameter vector [β₀, β₁, β₂] at step t"),
                ("η", "Step size scalar (learning rate)"),
            ],
            "numpy_code": (
                "beta = np.zeros(n_features, dtype=np.float64)\n"
                "beta = beta - learning_rate * gradients"
            ),
            "step_example": (
                f"At β=[0,0,0] on our standardized cohort, gradient ≈ [-59.4918, +11.5610, -1.0991]. "
                f"With Batch GD η=0.05, step 1 moves β¹ = [0,0,0] - 0.05*[-59.4918, +11.5610, -1.0991] = [+2.9746, -0.5780, +0.0550], "
                f"dropping MSE immediately toward Epoch-1 Batch GD MSE = {bgd_h[0]:.4f}."
            ),
            "actual_result": f"Batch GD decays monotonically from Epoch 1 MSE = {bgd_h[0]:.4f} to Epoch 1000 MSE = {bgd_h[-1]:.6f} (within {gd_sum['Batch GD']['abs_mse_diff_vs_normal_eq']:.2e} of Normal Eq).",
            "interpretation": "Because MSE over linear regression is globally convex and X is well-conditioned (κ = 1.0526), Gradient Descent smoothly finds the identical global optimum.",
            "viva_script": "Gradient Descent takes iterative downhill steps opposite the error gradient. Because standardized features give a nearly spherical MSE contour (condition number 1.05), all Gradient Descent variants converge directly toward the Normal Equation minimum.",
            "qa": [
                ("Why add a divergence guard (> 1e100) in regression.py?", "If someone passes an oversized learning rate like η = 2.0, weights oscillate exponentially and overflow float64; catching magnitude early gives a clean FloatingPointError instead of NaNs."),
            ],
        },
        {
            "id": 15,
            "category": "3. Calculus & Gradient Descent Optimization",
            "title": "Learning Rate (η & Decay Schedule)",
            "definition": "The learning rate η controls how large a step Gradient Descent moves along the negative gradient at each update.",
            "why_used": "Choosing stable η ensures rapid smooth contraction without overshooting; for noisy single-sample SGD we decay η over epochs so step noise dampens near the minimum.",
            "formula": r"\eta_{\text{Batch}} = 0.05, \qquad \eta_{\text{Mini-batch}} = 0.01, \qquad \eta_{\text{SGD}}(t) = \frac{0.01}{\sqrt{t + 1}}",
            "symbols": [
                ("η", "Base learning rate scalar"),
                ("t", "Zero-indexed epoch counter (0..99 in SGD)"),
            ],
            "numpy_code": (
                "# SGD inverse-sqrt learning rate decay\n"
                "for epoch in range(epochs):\n"
                "    current_rate = learning_rate / np.sqrt(epoch + 1)"
            ),
            "step_example": (
                "In SGD: at Epoch 1 (t=0), step rate = 0.01 / sqrt(1) = 0.010000; "
                "by Epoch 25 (t=24), step shrinks to 0.01 / 5 = 0.002000; "
                "at Epoch 100 (t=99), step shrinks to 0.01 / 10 = 0.001000—10x finer stability around the minimum."
            ),
            "actual_result": f"Decayed SGD (100 ep) stabilizes cleanly at Train MSE = {gd_sum['SGD']['final_train_mse']:.6f} (within {gd_sum['SGD']['abs_mse_diff_vs_normal_eq']:.6f} of exact minimum).",
            "interpretation": "Without inverse-sqrt decay, constant-step SGD would bounce wider around β̂; shrinking step size locks SGD right near the exact OLS solution.",
            "viva_script": "The learning rate balances speed against stability. Batch GD safely uses 0.05 because full-batch gradients are noiseless, whereas SGD uses 0.01 decaying by 1 over sqrt(epoch+1) so stochastic noise settles down as training finishes.",
            "qa": [
                ("What happens if η > 2 / λ_max(H) in Batch GD?", "Step overshoots the opposite valley wall each iteration, causing alternating exponential divergence."),
            ],
        },
        {
            "id": 16,
            "category": "3. Calculus & Gradient Descent Optimization",
            "title": "Epochs (Optimization Horizon)",
            "definition": "One epoch represents one complete pass over all 840 training observations—whether as 1 full batch step, 27 mini-batches, or 840 single-sample SGD updates.",
            "why_used": "Tracking training MSE per epoch lets us monitor convergence speed, detect early saturation, and compare per-epoch efficiency across optimization families.",
            "formula": r"\text{Weight Updates per Epoch} = \left\lceil \frac{N_{\text{train}}}{B} \right\rceil \quad (B=840 \implies 1,\; B=32 \implies 27,\; B=1 \implies 840)",
            "symbols": [
                ("N_train", "Training dataset size (840 observations)"),
                ("B", "Batch size per gradient update"),
            ],
            "numpy_code": (
                "for epoch in range(epochs):\n"
                "    # perform solver updates ...\n"
                "    history.append(mean_squared_error(y_arr, predict(X_arr, beta)))"
            ),
            "step_example": (
                f"In training_history.csv: Batch GD at Epoch 1 -> MSE {bgd_h[0]:.4f}, Epoch 2 -> {bgd_h[1]:.4f}, Epoch 20 -> {bgd_h[19]:.4f}. "
                f"Meanwhile SGD updates 840 times inside Epoch 1 alone, already ending Epoch 1 at {sgd_h[0]:.4f}!"
            ),
            "actual_result": "Frozen epoch budgets: Batch GD = 1,000 epochs (2,100 total CSV history rows across all 3 solvers), Mini-batch GD = 1,000 epochs, SGD = 100 epochs.",
            "interpretation": "Comparing losses at fixed Epoch 1 vs Epoch 100 reveals why counting gradient updates vs epochs distinguishes per-epoch speed from wall-clock speed.",
            "viva_script": "An epoch means seeing every training observation once. Batch GD does 1 update per epoch, Mini-batch does 27, and SGD does 840—explaining why SGD reaches low MSE in far fewer epochs despite taking more wall-clock seconds.",
            "qa": [
                ("Why did SGD run 100 epochs while Batch GD ran 1,000 epochs?", "SGD executes 840 inner loop updates per epoch (84,000 total updates in 100 epochs), whereas 1,000 epochs of Batch GD is 1,000 vectorized updates taking only ~15.7 ms."),
            ],
        },
        {
            "id": 17,
            "category": "3. Calculus & Gradient Descent Optimization",
            "title": "Batch Gradient Descent",
            "definition": "Batch GD computes the exact average gradient across all 840 training samples simultaneously before performing one deterministic weight update per epoch.",
            "why_used": "Demonstrates noiseless monotonic contraction directly onto the Normal Equation solution using pure vectorized linear algebra.",
            "formula": r"\beta^{(t+1)} = \beta^{(t)} - \eta \cdot \frac{2}{n} X_{\text{train}}^T \left(X_{\text{train}}\beta^{(t)} - y_{\text{train}}\right)",
            "symbols": [
                ("X_train, y_train", "Entire 840-row training cohort evaluated every step"),
                ("η", "Fixed step size = 0.05 across 1,000 epochs"),
            ],
            "numpy_code": (
                "for epoch in range(epochs):\n"
                "    gradients = (2.0 / n_samples) * (X_arr.T @ (X_arr @ beta - y_arr))\n"
                "    beta = beta - learning_rate * gradients"
            ),
            "step_example": (
                f"Batch GD epoch trace: Ep 1 MSE = {bgd_h[0]:.4f} -> Ep 5 = {bgd_h[4]:.4f} -> Ep 10 = {bgd_h[9]:.4f} -> "
                f"Ep 50 = {bgd_h[49]:.4f} -> Ep 1000 = {bgd_h[-1]:.6f}."
            ),
            "actual_result": (
                f"Batch GD: Train MSE = {comp_map['Batch GD']['Train_MSE']:.12f} (diff vs Normal Eq = {gd_sum['Batch GD']['abs_mse_diff_vs_normal_eq']:.2e}), "
                f"Test R² = {comp_map['Batch GD']['Test_R2']:.6f}, Runtime = {comp_map['Batch GD']['Runtime_seconds']:.6f} s."
            ),
            "interpretation": "Monotonic smooth exponential decay matches the Normal Equation parameters to ~10⁻¹⁵ on well-scaled features.",
            "viva_script": "Batch GD averages over all 840 rows every update. It decays monotonically with zero noise and matches our Normal Equation Train MSE to 15 decimal digits in 15.7 milliseconds.",
            "qa": [
                ("When would Batch GD fail practically even on convex MSE?", "When datasets have tens of millions of rows that cannot fit into RAM for a single X.T @ error pass."),
            ],
        },
        {
            "id": 18,
            "category": "3. Calculus & Gradient Descent Optimization",
            "title": "Stochastic Gradient Descent (SGD)",
            "definition": "SGD shuffles the training rows each epoch and updates parameters immediately after evaluating the gradient on one individual sample at a time.",
            "why_used": "Models large-scale streaming optimization behavior and contrasts noisy 1-sample updates against noiseless Batch GD.",
            "formula": r"\beta \leftarrow \beta - \eta_t \cdot 2 x_{(i)} \left(x_{(i)}^T \beta - y_{(i)}\right), \qquad \eta_t = \frac{0.01}{\sqrt{t+1}}",
            "symbols": [
                ("x_(i), y_(i)", "Single randomly shuffled ride i within epoch t"),
                ("ηₜ", "Inverse-sqrt decayed learning rate starting at 0.01 (seed=42)"),
            ],
            "numpy_code": (
                "for index in rng.permutation(n_samples):\n"
                "    prediction = float(X_arr[index] @ beta)\n"
                "    gradient = 2.0 * X_arr[index] * (prediction - y_arr[index])\n"
                "    beta = beta - current_rate * gradient"
            ),
            "step_example": (
                f"By completing 840 updates inside Epoch 1, SGD drops MSE from ~800+ down to {sgd_h[0]:.4f} in Epoch 1, "
                f"{sgd_h[9]:.4f} by Epoch 10, and {sgd_h[-1]:.6f} by Epoch 100."
            ),
            "actual_result": (
                f"SGD (100 ep): Train MSE = {comp_map['SGD']['Train_MSE']:.6f} (diff {gd_sum['SGD']['abs_mse_diff_vs_normal_eq']:.6f}), "
                f"Test R² = {comp_map['SGD']['Test_R2']:.6f}, Test MAE = {comp_map['SGD']['Test_MAE']:.6f} km/h, Runtime = {comp_map['SGD']['Runtime_seconds']:.6f} s."
            ),
            "interpretation": "Reaches within 0.005 MSE of the global minimum by Epoch 100, though pure Python per-sample looping makes wall-clock time slowest (~239 ms).",
            "viva_script": "SGD updates once per cyclist after shuffling every epoch with an inverse-square-root learning rate decay. It jumps near the optimal solution in just one epoch, though looping one sample at a time takes ~0.24 s.",
            "qa": [
                ("Why shuffle row indices every epoch?", "Preserving sorted order (e.g., all real rows then all synthetic rows) introduces bias; random permutation keeps gradient expectations unbiased."),
            ],
        },
        {
            "id": 19,
            "category": "3. Calculus & Gradient Descent Optimization",
            "title": "Mini-batch Gradient Descent",
            "definition": "Mini-batch GD splits the shuffled dataset into small contiguous slices (batch_size = 32), averaging gradients per batch to balance vectorized BLAS speed with fast convergence.",
            "why_used": "Bridges Batch GD and SGD, demonstrating standard modern ML optimization across 27 updates per epoch (26 full batches of 32 + 1 remainder batch of 8).",
            "formula": r"\beta \leftarrow \beta - \eta \cdot \frac{2}{|B_k|} X_{B_k}^T \left(X_{B_k}\beta - y_{B_k}\right), \qquad |B_k| \in \{32, 8\}",
            "symbols": [
                ("B_k", "Mini-batch index subset of size 32 (840 = 26 * 32 + 8)"),
                ("|B_k|", "Exact slice length (ensures unbiased mean even on final remainder slice)"),
            ],
            "numpy_code": (
                "for start in range(0, n_samples, batch_size):\n"
                "    idx = indices[start : start + batch_size]\n"
                "    gradients = (2.0 / len(idx)) * (X_arr[idx].T @ (X_arr[idx] @ beta - y_arr[idx]))\n"
                "    beta = beta - learning_rate * gradients"
            ),
            "step_example": (
                f"Mini-batch Epoch 1 takes 27 vectorized updates, ending Epoch 1 at {mbgd_h[0]:.4f} (halfway between Batch GD {bgd_h[0]:.4f} and SGD {sgd_h[0]:.4f}), "
                f"Epoch 5 at {mbgd_h[4]:.4f}, and Epoch 1000 at {mbgd_h[-1]:.6f}."
            ),
            "actual_result": (
                f"Mini-batch GD (1,000 ep, lr=0.01, b=32): Train MSE = {comp_map['Mini-batch GD']['Train_MSE']:.6f} "
                f"(diff {gd_sum['Mini-batch GD']['abs_mse_diff_vs_normal_eq']:.6f}), Test R² = {comp_map['Mini-batch GD']['Test_R2']:.6f}, Runtime = {comp_map['Mini-batch GD']['Runtime_seconds']:.6f} s."
            ),
            "interpretation": "Faster per epoch than Batch GD and faster in wall-clock time than SGD (159.6 ms for 1,000 epochs vs 239 ms for 100 SGD epochs), with tiny constant-lr jitter (+0.0024 above minimum MSE).",
            "viva_script": "Mini-batch GD processes 32 riders per matrix multiply. With 840 rows it takes 27 steps per epoch—combining vectorized speed with smoother updates than single-sample SGD.",
            "qa": [
                ("Why did Mini-batch GD score Test R² = 0.496108 vs Normal Equation 0.496097?", "The 0.000011 difference is pure finite-sample noise on the 160-row test split; Normal Equation strictly has lower Training MSE (44.290893 vs 44.293317)."),
            ],
        },
        {
            "id": 20,
            "category": "4. Model Evaluation & Residual Diagnostics",
            "title": "Residuals & Error Diagnostics",
            "definition": "A residual eᵢ = yᵢ − ŷᵢ is the signed difference between observed real cycling speed and model prediction on unseen holdout rides.",
            "why_used": "Residual diagnostics verify zero error bias, check homoscedasticity vs. predicted speed, assess normality (skewness/kurtosis), and uncover model limitations like negative extrapolation.",
            "formula": r"e_i = y_i - \hat{y}_i, \qquad \text{Skew} = \frac{1}{n}\sum \left(\frac{e_i - \bar{e}}{s_e}\right)^3, \quad \text{ExKurt} = \frac{1}{n}\sum \left(\frac{e_i - \bar{e}}{s_e}\right)^4 - 3",
            "symbols": [
                ("eᵢ", "Prediction error in km/h (positive = rider rode faster than predicted)"),
                ("Skew, ExKurt", "Normalized 3rd moment asymmetry and 4th moment tail weight relative to Gaussian (0)"),
            ],
            "numpy_code": (
                "residuals = y_true - y_pred\n"
                "mean_res = float(np.mean(residuals))\n"
                "std_res = float(np.std(residuals, ddof=1))"
            ),
            "step_example": (
                f"First 3 test rows: {ids_t3[0]} ({y3[0]:.4f} - {yh3[0]:.4f} = {e3[0]:+.4f} km/h), "
                f"{ids_t3[1]} ({y3[1]:.4f} - ({yh3[1]:.4f}) = {e3[1]:+.4f} km/h -> massive positive error because unconstrained OLS predicted negative speed!), "
                f"{ids_t3[2]} ({y3[2]:.4f} - {yh3[2]:.4f} = {e3[2]:+.4f} km/h)."
            ),
            "actual_result": (
                f"Test Residuals (n=160): mean = +{res_d['mean']:.4f} km/h, median = {res_d['median']:.4f}, std = {res_d['std']:.4f}, "
                f"IQR = {res_d['iqr']:.4f}, range = [{res_d['min']:.4f}, +{res_d['max']:.4f}], skewness = +{res_d['skewness']:.4f}, "
                f"excess kurtosis = +{res_d['excess_kurtosis']:.4f}, corr(y_hat, residual) = {res_d['corr_predicted_vs_residual']:.4f}."
            ),
            "interpretation": "Central residuals look balanced and nearly symmetric around 0 (Shapiro-Wilk p = 0.2303 in notebook verification), while large ±17–19 km/h tails reflect missing wind, power output (Watts), and extreme uphill nonlinearity.",
            "viva_script": "Residuals tell us what the model missed. On 160 real holdout rides, mean error is near zero (+0.30 km/h) and uncorrelated with predictions (r = -0.092), but ±6.49 km/h spread confirms strong unmeasured factors like cyclist power and headwinds.",
            "qa": [
                ("Why wasn't residual mean exactly 0.0000 on test data?", "OLS residuals sum identically to zero on training data (because of the bias column), whereas on unseen real holdout data sample variability gives +0.2982 km/h."),
            ],
        },
        {
            "id": 21,
            "category": "4. Model Evaluation & Residual Diagnostics",
            "title": "Coefficient of Determination (R²)",
            "definition": "R² measures the proportion of total target speed variance explained by the regression model relative to always predicting the test sample mean.",
            "why_used": "Provides a dimensionless accuracy score bounded above by 1.0 that stays independent of speed units and directly communicates model explanatory power.",
            "formula": r"R^2 = 1 - \frac{\text{SS}_{\text{res}}}{\text{SS}_{\text{tot}}} = 1 - \frac{\sum_{i=1}^{n}(y_i - \hat{y}_i)^2}{\sum_{i=1}^{n}(y_i - \bar{y})^2}",
            "symbols": [
                ("SS_res", "Residual Sum of Squares = sum((y_i - y_hat_i)^2)"),
                ("SS_tot", "Total Sum of Squares around test mean y_bar"),
            ],
            "numpy_code": (
                "ss_res = float(np.sum((yt - yp) ** 2))\n"
                "ss_tot = float(np.sum((yt - np.mean(yt)) ** 2))\n"
                "r2 = 1.0 - (ss_res / ss_tot)"
            ),
            "step_example": (
                f"For full test set n=160: Test MSE = {tm['MSE']:.4f} -> SS_res = 160 * {tm['MSE']:.4f} = {160*tm['MSE']:,.2f}. "
                f"With SS_res / SS_tot = {1 - tm['R2']:.6f}, R² = 1 - {1 - tm['R2']:.6f} = {tm['R2']:.6f} (49.61%)."
            ),
            "actual_result": f"Real-Only Test R² (n=160): Normal Equation = {tm['R2']:.6f} (49.61%), SGD = {comp_map['SGD']['Test_R2']:.6f}, Mini-batch = {comp_map['Mini-batch GD']['Test_R2']:.6f}.",
            "interpretation": "Road gradient and weight explain ~49.6% of cycling speed variance across diverse real cyclists; the remaining ~50.4% reflects unmeasured wattage, wind, drafting, aerodynamics, and traffic.",
            "viva_script": "R-squared is 0.4961 on strictly unseen real rides, meaning road gradient and weight together explain just under half of real-world cycling speed variation—realistic and expected without cyclist power meter wattage.",
            "qa": [
                ("Why is R² ≈ 0.50 actually a trustworthy strength rather than a flaw?", "Real-world outdoor riding mixes fast racing clubs and casual rides without power-meter controls; artificially forcing R² = 0.99 would signal synthetic overfitting or target leakage."),
            ],
        },
        {
            "id": 22,
            "category": "4. Model Evaluation & Residual Diagnostics",
            "title": "Adjusted R²",
            "definition": "Adjusted R² penalizes R² for model complexity (number of predictors p) relative to sample size n, preventing artificial score inflation from useless variables.",
            "why_used": "Evaluates whether keeping two predictors (road_gradient and rider_weight) stays justified against degrees of freedom on n=160 test samples.",
            "formula": r"R^2_{\text{adj}} = 1 - \frac{(1 - R^2)(n - 1)}{n - p - 1}",
            "symbols": [
                ("n", "Test sample size (160)"),
                ("p", "Number of predictor features excluding intercept (p = 2)"),
            ],
            "numpy_code": "adj_r2 = float(1.0 - ((1.0 - r2) * (n_samples - 1) / (n_samples - n_features - 1)))",
            "step_example": (
                f"Plug R² = {tm['R2']:.6f}, n = 160, p = 2: 1 - R² = {1-tm['R2']:.6f}; multiplier (160-1)/(160-2-1) = 159/157 = {159/157:.6f}. "
                f"Adjusted R² = 1 - ({1-tm['R2']:.6f} * {159/157:.6f}) = {tm['Adjusted_R2']:.6f}."
            ),
            "actual_result": f"Final Model Adjusted R² = {tm['Adjusted_R2']:.6f} (only 0.0064 below unadjusted R² = {tm['R2']:.6f}).",
            "interpretation": "Because n=160 is large relative to p=2, the overfitting penalty is tiny (~0.64 percentage points).",
            "viva_script": "Adjusted R-squared adjusts for predictor count p=2 over 160 test rows, dropping modestly from 0.4961 to 0.4897 and confirming our 2-feature model does not overfit.",
            "qa": [
                ("When can Adjusted R² actually drop while R² increases?", "Whenever adding a useless noisy feature improves R² by less than one degree-of-freedom share (1 / (n-p-1))."),
            ],
        },
        {
            "id": 23,
            "category": "5. SVD, Resampling & Information Theory",
            "title": "Singular Value Decomposition (SVD)",
            "definition": "SVD factors any rectangular matrix X (n x d) into orthonormal left singular vectors U, diagonal singular values Σ, and orthogonal right singular directions Vᵀ.",
            "why_used": "Diagnoses geometric conditioning (ratio σ_max/σ_min), checks energy retention across orthogonal feature modes, and provides an ultra-stable path to OLS solving.",
            "formula": r"X = U \Sigma V^T, \qquad \text{Information Retention}(k) = \frac{\sum_{i=1}^{k} \sigma_i^2}{\sum_{j=1}^{r} \sigma_j^2}",
            "symbols": [
                ("U, Vᵀ", "Orthonormal matrices: U ∈ R^(840x3), Vᵀ ∈ R^(3x3)"),
                ("σ₁ ≥ σ₂ ≥ σ₃", "Singular values ordered by spectral energy magnitude"),
            ],
            "numpy_code": (
                "u, s, vt = np.linalg.svd(X_arr, full_matrices=False)\n"
                "reconstructed = (u * s) @ vt"
            ),
            "step_example": (
                f"Standardized X singular values = [{svals[0]:.4f}, {svals[1]:.4f}, {svals[2]:.4f}]; squared energies = [{energy[0]:.2f}, {energy[1]:.2f}, {energy[2]:.2f}] "
                f"(sum = {np.sum(energy):.2f}). Retention: k=1 -> {cum_ret[0]*100:.2f}%, k=2 -> {cum_ret[1]*100:.2f}%, k=3 -> {cum_ret[2]*100:.2f}%."
            ),
            "actual_result": (
                f"Condition κ = {diag['design_matrix_algebra']['standardized_with_intercept']['condition_number']:.6f}; "
                f"Max SVD reconstruction error ||X - UΣVᵀ||∞ = {svd_v['max_reconstruction_error']:.3e}."
            ),
            "interpretation": "Nearly equal singular values (~29.7, 29.0, 28.2) mean every mode carries ~32–35% of geometric variance—standardization makes the design space nearly spherical.",
            "viva_script": "SVD splits X into orthogonal geometric directions UΣVᵀ. All three singular values lie close together around 28 to 30, giving condition number 1.0526 and reconstructing X_train within 2.22e-15.",
            "qa": [
                ("Why couldn't we drop mode 3 for dimensionality reduction here?", "Each mode retains ~31.6–35.0% of orthogonal design energy; all 3 dimensions are minimal and necessary."),
            ],
        },
        {
            "id": 24,
            "category": "5. SVD, Resampling & Information Theory",
            "title": "Moore–Penrose Pseudoinverse (X⁺)",
            "definition": "The Moore–Penrose pseudoinverse X⁺ = V Σ⁺ Uᵀ generalizes matrix inversion to arbitrary rectangular or rank-deficient matrices by inverting only non-zero singular values.",
            "why_used": "Provides a cross-check solver β̂_SVD = X⁺y against the Normal Equation and accelerates our 1,000 Monte Carlo refits via precomputed X⁺ @ y_sim.",
            "formula": r"X^+ = V \Sigma^+ U^T, \qquad \hat{\beta}_{\text{SVD}} = X^+ y",
            "symbols": [
                ("X⁺", "Pseudoinverse matrix of shape (3, 840)"),
                ("Σ⁺", "Diagonal matrix with 1/σᵢ where σᵢ > rcond * max(σ), else 0"),
            ],
            "numpy_code": (
                "cutoff = rcond * np.max(s)\n"
                "s_inv = np.where(s > cutoff, 1.0 / s, 0.0)\n"
                "x_pinv = (vt.T * s_inv) @ u.T\n"
                "beta_svd = x_pinv @ y"
            ),
            "step_example": (
                f"Reciprocals 1/sᵢ = [1/{svals[0]:.4f}={1/svals[0]:.6f}, 1/{svals[1]:.4f}={1/svals[1]:.6f}, 1/{svals[2]:.4f}={1/svals[2]:.6f}]. "
                f"Multiplying (Vt.T * s_inv) @ U.T gives shape {svd_v['pseudoinverse_shape']}; then x_pinv @ y_train produces β̂_SVD directly."
            ),
            "actual_result": f"X⁺ shape = {svd_v['pseudoinverse_shape']}; Max |β_SVD - β_NormalEq| = {svd_v['max_abs_coef_diff_vs_normal_eq']:.3e} (machine epsilon match).",
            "interpretation": "Proves Normal Equation and SVD minimum-norm least squares yield the exact same plane down to 15 decimal places.",
            "viva_script": "The Moore-Penrose pseudoinverse uses SVD to safely invert non-zero singular directions into X⁺ of shape 3-by-840. Multiplying X⁺y matches the Normal Equation within 4.44e-15.",
            "qa": [
                ("Why is SVD pseudoinverse safer than Normal Equation on correlated features?", "Normal Equation squares condition number to κ² inside XᵀX, whereas SVD solves directly at κ without squaring rounding errors."),
            ],
        },
        {
            "id": 25,
            "category": "5. SVD, Resampling & Information Theory",
            "title": "Monte Carlo Simulation (Bootstrap Coefficient Uncertainty)",
            "definition": "Monte Carlo simulation draws repeated random samples from a noise model to measure how sensitive estimated quantities are to finite-sample variability.",
            "why_used": "Quantifies 95% confidence intervals on all three regression coefficients via 1,000 residual-resampling trials (seed=42) without assuming Gaussian residual errors.",
            "formula": r"y^{(b)} = \hat{y}_{\text{train}} + \varepsilon^{(b)}, \quad \hat{\beta}^{(b)} = X^+ y^{(b)} \qquad (b = 1,\dots,1000)",
            "symbols": [
                ("ε^(b)", "840 residuals sampled with replacement from empirical training residuals"),
                ("β̂^(b)", "Standardized OLS slope vector refitted on synthetic trial b"),
            ],
            "numpy_code": (
                "for trial in range(1000):\n"
                "    sampled_noise = rng.choice(residuals, size=n_samples, replace=True)\n"
                "    betas[trial] = x_pinv @ (y_hat + sampled_noise)"
            ),
            "step_example": (
                f"Using precomputed X⁺ (3x840) across B=1,000 draws (seed=42), empirical 2.5% and 97.5% quantiles of simulated β_weight form "
                f"[{mc['beta_ci95_lower'][2]:.6f}, {mc['beta_ci95_upper'][2]:.6f}] in standardized units "
                f"(divide by σ_w={s_w:.4f} -> [{mc['beta_ci95_lower'][2]/s_w:+.5f}, {mc['beta_ci95_upper'][2]/s_w:+.5f}] km/h per kg)."
            ),
            "actual_result": (
                f"MC 95% CIs (std): Intercept [{mc['beta_ci95_lower'][0]:.4f}, {mc['beta_ci95_upper'][0]:.4f}]; "
                f"Road Gradient [{mc['beta_ci95_lower'][1]:.4f}, {mc['beta_ci95_upper'][1]:.4f}]; "
                f"Rider Weight [{mc['beta_ci95_lower'][2]:.4f}, {mc['beta_ci95_upper'][2]:.4f}]."
            ),
            "interpretation": "Crucial distinction: this quantifies coefficient estimation uncertainty (proving rider_weight CI contains 0, so a weight effect is NOT statistically established)—it is NOT estimating the probability that one future ride exceeds a speed threshold.",
            "viva_script": "Our 1,000-trial residual bootstrap resamples training errors to quantify coefficient uncertainty. Road gradient stays strictly negative [-6.22, -5.31], while rider weight spans zero [-0.1887, +0.6810], proving body weight's effect isn't statistically established here.",
            "qa": [
                ("Does this Monte Carlo tell you the chance a 70 kg cyclist hits >20 km/h on a 5% hill?", "No! That would be predictive interval sampling of individual ride noise, whereas our simulation estimates uncertainty in the fitted regression slopes β̂."),
            ],
        },
        {
            "id": 26,
            "category": "5. SVD, Resampling & Information Theory",
            "title": "Shannon Entropy (H)",
            "definition": "Shannon entropy measures average information uncertainty (in bits) across discrete outcome bins; equal-count bins yield maximum uniform entropy log2(K).",
            "why_used": "Establishes the baseline uncertainty of cycling speed discretized into 5 quantile bins before checking how much uncertainty each predictor removes.",
            "formula": r"H(Y) = -\sum_{c=1}^{K} p(y_c) \log_2 p(y_c)",
            "symbols": [
                ("H(Y)", "Marginal target entropy measured in bits"),
                ("p(y_c)", "Empirical probability fraction inside quantile bin c (K = 5 bins -> p ≈ 0.20)"),
            ],
            "numpy_code": (
                "_, counts = np.unique(labels, return_counts=True)\n"
                "probs = counts / labels.size\n"
                "entropy_bits = float(-np.sum(probs * np.log2(probs)))"
            ),
            "step_example": (
                "Discretizing 840 training speeds into 5 equal-count quintiles gives p_c = 168/840 = 0.20 per bin: "
                "H(Y) = -5 * (0.20 * log2(0.20)) = log2(5) = 2.321928 bits."
            ),
            "actual_result": f"Training Target Entropy H(average_speed) = {ig_g['target_entropy_bits']:.6f} bits.",
            "interpretation": "Provides an exact, distribution-free baseline (2.3219 bits) capturing all speed spread prior to conditioning on predictors.",
            "viva_script": "Shannon entropy measures total unpredictability in bits. Splitting 840 speeds into five quintile bins produces the maximum five-class baseline entropy of 2.3219 bits.",
            "qa": [
                ("Why use log base 2 inside Shannon entropy?", "Base-2 logarithms express uncertainty cleanly in binary bits rather than nats (base e)."),
            ],
        },
        {
            "id": 27,
            "category": "5. SVD, Resampling & Information Theory",
            "title": "Information Gain (Mutual Information)",
            "definition": "Information Gain IG(Y; X) = H(Y) − H(Y | X) measures the reduction in target entropy achieved after knowing a binned predictor feature X, capturing nonlinear as well as linear signal.",
            "why_used": "Confirms without assuming linearity which variable actually reduces uncertainty in cycling speed.",
            "formula": r"\text{IG}(Y; X) = H(Y) - \sum_{v=1}^{5} P(X=v)\,H(Y \mid X=v), \qquad \text{Norm IG} = \frac{\text{IG}(Y; X)}{H(Y)}",
            "symbols": [
                ("H(Y | X)", "Weighted conditional entropy of speed across predictor quantile bins"),
                ("IG(Y; X)", "Entropy bits gained by splitting on feature X"),
            ],
            "numpy_code": (
                "h_y = shannon_entropy(y_bins)\n"
                "h_y_given_x = sum((np.sum(x_bins==v)/len(y_bins)) * shannon_entropy(y_bins[x_bins==v]) for v in np.unique(x_bins))\n"
                "ig = max(0.0, h_y - h_y_given_x)"
            ),
            "step_example": (
                f"Baseline H(Y) = {ig_g['target_entropy_bits']:.6f} bits. Conditioning on 5-bin road_gradient cuts entropy to "
                f"H(Y|grad) = {ig_g['conditional_entropy_bits']:.6f} -> IG = {ig_g['target_entropy_bits']:.6f} - {ig_g['conditional_entropy_bits']:.6f} = "
                f"{ig_g['information_gain_bits']:.6f} bits ({ig_g['normalized_information_gain']*100:.2f}%)."
            ),
            "actual_result": (
                f"road_gradient IG = {ig_g['information_gain_bits']:.6f} bits ({ig_g['normalized_information_gain']*100:.3f}%); "
                f"rider_weight IG = {ig_w['information_gain_bits']:.6f} bits ({ig_w['normalized_information_gain']*100:.3f}%)."
            ),
            "interpretation": "Road gradient delivers over 12.5x higher information gain than rider weight, verifying non-linearly that gradient drives speed while weight carries minimal standalone signal.",
            "viva_script": "Information Gain checks how much entropy disappears once we group rides by gradient or weight. Road gradient drops speed entropy by 10.79%, whereas rider weight reduces only 0.86%—confirming without linear assumptions that slope dominates.",
            "qa": [
                ("Why check Information Gain alongside OLS and Pearson correlation?", "Correlation only detects straight-line relationships; Information Gain proves weight didn't just have a hidden U-shaped or curved effect missed by linear regression."),
            ],
        },
    ]
