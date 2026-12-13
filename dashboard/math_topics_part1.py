"""Structured topic definitions (Topics 1-11: Statistics & Linear Algebra) using frozen project data."""

from __future__ import annotations

from typing import Any
import numpy as np
import pandas as pd


def get_part1_topics(
    df: pd.DataFrame,
    fm: dict[str, Any],
    diag: dict[str, Any],
) -> list[dict[str, Any]]:
    """Build detailed 10-part educational records for Topics 1 through 11."""
    train = df[df["split"] == "train"].reset_index(drop=True)
    # Use first 3 training rows for transparent human-traceable arithmetic examples
    s3 = train.iloc[:3]
    g3 = s3["road_gradient"].to_numpy(dtype=np.float64)
    w3 = s3["rider_weight"].to_numpy(dtype=np.float64)
    v3 = s3["average_speed"].to_numpy(dtype=np.float64)
    ids3 = s3["observation_id"].tolist()

    g3_mean = float(np.mean(g3))
    v3_mean = float(np.mean(v3))
    g3_var = float(np.sum((g3 - g3_mean) ** 2) / 2.0)
    g3_std = float(np.sqrt(g3_var))
    cov3_gv = float(np.sum((g3 - g3_mean) * (v3 - v3_mean)) / 2.0)
    v3_std = float(np.sqrt(np.sum((v3 - v3_mean) ** 2) / 2.0))
    corr3_gv = float(cov3_gv / (g3_std * v3_std))

    # Standardization example using OBS_0001
    row0 = train.iloc[0]
    m_g, m_w = fm["standardization"]["means"]
    s_g, s_w = fm["standardization"]["standard_deviations"]
    z0_g = (float(row0["road_gradient"]) - m_g) / s_g
    z0_w = (float(row0["rider_weight"]) - m_w) / s_w

    # Actual full training diagnostics
    biv = diag["training_bivariate_summary"]
    stats_g = biv["summary_stats"]["road_gradient"]
    stats_w = biv["summary_stats"]["rider_weight"]
    stats_v = biv["summary_stats"]["average_speed"]
    cov_mat = biv["covariance_matrix"]
    corr_mat = biv["correlation_matrix"]
    alg_raw = diag["design_matrix_algebra"]["raw_with_intercept"]
    alg_std = diag["design_matrix_algebra"]["standardized_with_intercept"]
    sc = fm["standardized_coefficients"]
    oc = fm["original_unit_coefficients"]

    # Mini 2x2 Gram matrix from first 2 standardized training rows [1, z_g] for readable step arithmetic
    z_g2 = (g3[:2] - m_g) / s_g
    X2 = np.column_stack(([1.0, 1.0], z_g2))
    G2 = X2.T @ X2
    det2 = float(np.linalg.det(G2))

    return [
        {
            "id": 1,
            "category": "1. Descriptive & Bivariate Statistics",
            "title": "Mean (Arithmetic Average)",
            "definition": "The arithmetic mean is the central balance point of a numeric variable, obtained by summing all n observations and dividing by the count n.",
            "why_used": "We compute training means to understand baseline cycling speeds, gradients, and rider weights, and strictly fit our z-score standardizer (μ_train) without looking at the test split.",
            "formula": r"\bar{x} = \frac{1}{n}\sum_{i=1}^{n} x_i",
            "symbols": [
                ("x̄ (or μ)", "Arithmetic sample mean of the variable"),
                ("n", "Number of observations in the training split (n = 840)"),
                ("xᵢ", "The i-th observed measurement (e.g., speed in km/h or gradient in %)"),
            ],
            "numpy_code": (
                "def compute_mean(values: np.ndarray) -> float:\n"
                "    arr = np.asarray(values, dtype=np.float64)\n"
                "    return float(np.sum(arr) / arr.size)"
            ),
            "step_example": (
                f"Using the first 3 training rides ({ids3[0]}={v3[0]:.4f}, {ids3[1]}={v3[1]:.4f}, {ids3[2]}={v3[2]:.4f} km/h): "
                f"sum = {v3[0]:.4f} + {v3[1]:.4f} + {v3[2]:.4f} = {np.sum(v3):.4f} km/h -> "
                f"mean = {np.sum(v3):.4f} / 3 = {v3_mean:.4f} km/h."
            ),
            "actual_result": (
                f"Training Means (n=840): road_gradient = {stats_g['mean']:.6f} %, "
                f"rider_weight = {stats_w['mean']:.6f} kg, average_speed = {stats_v['mean']:.6f} km/h."
            ),
            "interpretation": "Training rides average nearly flat terrain (+0.2542% grade), ~71.70 kg rider mass, and ~29.75 km/h average speed.",
            "viva_script": "The mean gives each variable's center of mass. In this project, we compute the training mean (~29.75 km/h speed, 0.25% grade, 71.70 kg weight) from scratch in NumPy and freeze the training predictor means for scaling unseen test inputs without leakage.",
            "qa": [
                ("Why did you compute means only on the 840 training rows instead of all 1,000?", "Using test rows when fitting μ and σ leaks holdout distribution knowledge into preprocessing; train-only standardization guarantees fair test evaluation."),
            ],
        },
        {
            "id": 2,
            "category": "1. Descriptive & Bivariate Statistics",
            "title": "Variance (Sample & Population)",
            "definition": "Variance measures the average squared deviation of observations around their mean, quantifying total spread in squared units.",
            "why_used": "We compute sample variance (ddof=1) for descriptive diagnostics and population variance (ddof=0) inside standard deviation during z-score feature scaling.",
            "formula": r"s^2 = \frac{1}{n - 1}\sum_{i=1}^{n} (x_i - \bar{x})^2",
            "symbols": [
                ("s²", "Unbiased sample variance (Bessel-corrected with ddof=1)"),
                ("xᵢ − x̄", "Signed deviation of observation i from the mean"),
                ("n − 1", "Degrees of freedom correction removing downward bias when estimating from a sample"),
            ],
            "numpy_code": (
                "def compute_variance(values: np.ndarray, ddof: int = 1) -> float:\n"
                "    mean_val = float(np.sum(values) / values.size)\n"
                "    return float(np.sum((values - mean_val) ** 2) / (values.size - ddof))"
            ),
            "step_example": (
                f"Using road_gradient on first 3 train rows [{g3[0]:.4f}, {g3[1]:.4f}, {g3[2]:.4f}]%: "
                f"mean = {g3_mean:.4f}%. Deviations: [{g3[0]-g3_mean:+.4f}, {g3[1]-g3_mean:+.4f}, {g3[2]-g3_mean:+.4f}]. "
                f"Sum of squares = {np.sum((g3-g3_mean)**2):.6f} -> s² = {np.sum((g3-g3_mean)**2):.6f} / (3 - 1) = {g3_var:.6f} (%)²."
            ),
            "actual_result": (
                f"Training Sample Variances (n=840, ddof=1): road_gradient = {stats_g['variance']:.6f} (%)², "
                f"rider_weight = {stats_w['variance']:.6f} kg², average_speed = {stats_v['variance']:.6f} (km/h)²."
            ),
            "interpretation": "Rider weight has large raw numeric variance (89.90 kg²) compared with road gradient (4.33 %²), which directly explains why unscaled gradient descent struggles unless we standardize.",
            "viva_script": "Variance tracks how widely speeds, weights, and gradients scatter around their averages. Because gradient variance is 4.33 whereas weight variance is nearly 90, scaling features to unit variance prevents Gradient Descent from favoring weight steps.",
            "qa": [
                ("Why is denominator n - 1 in math_foundations.py but n in preprocessing.py?", "Sample variance estimators use Bessel's correction (n-1) for unbiased statistical reporting, whereas standardizing feature columns by empirical population SD (ddof=0) simply rescales coordinates deterministically."),
            ],
        },
        {
            "id": 3,
            "category": "1. Descriptive & Bivariate Statistics",
            "title": "Standard Deviation",
            "definition": "Standard deviation is the positive square root of variance, returning spread back into the original physical units of measurement (%, kg, km/h).",
            "why_used": "We use sample SD to interpret real-world variability (and check residual spread) and training feature SD (ddof=0) to normalize predictors to unit scale.",
            "formula": r"s = \sqrt{\frac{1}{n - 1}\sum_{i=1}^{n} (x_i - \bar{x})^2}, \qquad z_i = \frac{x_i - \mu_{\text{train}}}{\sigma_{\text{train}}}",
            "symbols": [
                ("s (or σ)", "Standard deviation in original units"),
                ("zᵢ", "Standardized (dimensionless) feature value used during training"),
                ("μ_train, σ_train", "Mean and population SD (ddof=0) frozen from training data"),
            ],
            "numpy_code": (
                "def compute_std(values: np.ndarray, ddof: int = 1) -> float:\n"
                "    var = np.sum((values - np.mean(values)) ** 2) / (values.size - ddof)\n"
                "    return float(np.sqrt(var))"
            ),
            "step_example": (
                f"From the 3-ride gradient variance s² = {g3_var:.6f} (%)², s = sqrt({g3_var:.6f}) = {g3_std:.4f}%. "
                f"To z-score normalize {ids3[0]} (grad={row0['road_gradient']}%, weight={row0['rider_weight']} kg) using training scaling: "
                f"z_grad = ({row0['road_gradient']} - {m_g:.6f}) / {s_g:.6f} = {z0_g:.6f}; "
                f"z_weight = ({row0['rider_weight']} - {m_w:.6f}) / {s_w:.6f} = {z0_w:.6f}."
            ),
            "actual_result": (
                f"Sample SD (ddof=1): Grad = {stats_g['std']:.6f} %, Weight = {stats_w['std']:.6f} kg, Speed = {stats_v['std']:.6f} km/h. "
                f"Standardizer SD (ddof=0): Grad = {s_g:.6f} %, Weight = {s_w:.6f} kg."
            ),
            "interpretation": "A typical training observation fluctuates ±2.08% in gradient, ±9.48 kg in body weight, and ±8.82 km/h in speed around the cohort center.",
            "viva_script": "Standard deviation brings variance back into interpretable units like km/h or %. Dividing centered predictors by their training SD transforms road gradient and rider weight onto an equal dimensionless scale.",
            "qa": [
                ("Why did standardized slopes need unstandardization afterward?", "Gradient descent and Normal Equation solve in z-score units for numerical conditioning, so dividing slopes by σ_train restores physical meaning in km/h per % and km/h per kg."),
            ],
        },
        {
            "id": 4,
            "category": "1. Descriptive & Bivariate Statistics",
            "title": "Covariance & Covariance Matrix",
            "definition": "Covariance measures the joint linear co-movement of two variables: positive when both move above their means together, negative when one rises while the other falls.",
            "why_used": "We construct the 3x3 sample covariance matrix across [road_gradient, rider_weight, average_speed] to examine feature-target direction and predictor dependence before fitting regression.",
            "formula": r"\text{Cov}(x, y) = \frac{1}{n - 1}\sum_{i=1}^{n} (x_i - \bar{x})(y_i - \bar{y}), \qquad \Sigma = \frac{1}{n-1}\tilde{X}^T \tilde{X}",
            "symbols": [
                ("Cov(x, y)", "Sample covariance in units of x multiplied by units of y"),
                ("X̃", "Mean-centered data matrix (each column minus its column mean)"),
                ("Σ", "Symmetric 3×3 covariance matrix whose diagonal equals column variances"),
            ],
            "numpy_code": (
                "def compute_covariance_matrix(X: np.ndarray, ddof: int = 1) -> np.ndarray:\n"
                "    centered = X - np.mean(X, axis=0)\n"
                "    return (centered.T @ centered) / (X.shape[0] - ddof)"
            ),
            "step_example": (
                f"On first 3 training rows: gradient deviations = [{g3[0]-g3_mean:+.4f}, {g3[1]-g3_mean:+.4f}, {g3[2]-g3_mean:+.4f}]%, "
                f"speed deviations = [{v3[0]-v3_mean:+.4f}, {v3[1]-v3_mean:+.4f}, {v3[2]-v3_mean:+.4f}] km/h. "
                f"Sum of products = {np.sum((g3-g3_mean)*(v3-v3_mean)):+.4f} -> Cov = {np.sum((g3-g3_mean)*(v3-v3_mean)):+.4f} / 2 = {cov3_gv:+.4f} (%·km/h)."
            ),
            "actual_result": (
                f"Full Train (n=840): Cov(gradient, speed) = {cov_mat[0][2]:.6f}, "
                f"Cov(weight, speed) = {cov_mat[1][2]:+.6f}, Cov(gradient, weight) = {cov_mat[0][1]:.6f}."
            ),
            "interpretation": "Negative covariance (-12.03) confirms higher gradients co-occur with slower speeds; small Cov(grad, weight) = -1.01 shows nearly independent predictors.",
            "viva_script": "Covariance captures directional co-variation. In our training matrix, Cov(gradient, speed) is -12.03 (% km/h), immediately showing an inverse terrain-speed relationship, while weight and speed co-vary weakly at +5.21.",
            "qa": [
                ("What is the main weakness of raw covariance alone?", "Its magnitude depends on units—converting weight from kg to grams multiplies Cov(weight, speed) by 1,000 without changing strength. Dividing by s_x * s_y fixes that via Pearson correlation."),
            ],
        },
        {
            "id": 5,
            "category": "1. Descriptive & Bivariate Statistics",
            "title": "Pearson Correlation Coefficient",
            "definition": "Pearson correlation normalizes covariance by the product of both standard deviations, constraining linear association strength strictly between -1 and +1.",
            "why_used": "We compute the 3x3 correlation matrix to measure linear predictive signal of each feature on speed and verify low multicollinearity between gradient and rider weight.",
            "formula": r"r_{xy} = \frac{\text{Cov}(x, y)}{s_x \, s_y} = \frac{\sum_{i=1}^{n} (x_i - \bar{x})(y_i - \bar{y})}{\sqrt{\sum (x_i - \bar{x})^2}\sqrt{\sum (y_i - \bar{y})^2}}",
            "symbols": [
                ("r_xy", "Dimensionless Pearson linear correlation coefficient in [-1, +1]"),
                ("sₓ, sᵧ", "Sample standard deviations of variables x and y"),
            ],
            "numpy_code": (
                "def compute_correlation_matrix(X: np.ndarray) -> np.ndarray:\n"
                "    cov_mat = compute_covariance_matrix(X, ddof=1)\n"
                "    stds = np.sqrt(np.diag(cov_mat))\n"
                "    return cov_mat / np.outer(stds, stds)"
            ),
            "step_example": (
                f"Using the 3-ride subset: Cov(grad, speed) = {cov3_gv:+.4f}, s_grad = {g3_std:.4f}, s_speed = {v3_std:.4f}. "
                f"Denominator = {g3_std:.4f} * {v3_std:.4f} = {g3_std*v3_std:.4f}. "
                f"Pearson r = {cov3_gv:.4f} / {g3_std*v3_std:.4f} = {corr3_gv:+.4f}."
            ),
            "actual_result": (
                f"Full Train (n=840): r(road_gradient, average_speed) = {corr_mat[0][2]:.6f}; "
                f"r(rider_weight, average_speed) = {corr_mat[1][2]:+.6f}; "
                f"r(road_gradient, rider_weight) = {corr_mat[0][1]:.6f}."
            ),
            "interpretation": "Road gradient exhibits strong inverse linear correlation (-0.6555), rider weight shows near-zero raw linear correlation (+0.0623), and near-zero inter-feature correlation (-0.0512) rules out collinearity. Note: correlation reflects observed riding behavior, NOT causation.",
            "viva_script": "Pearson r standardizes covariance onto [-1, +1]. Gradient correlates strongly and negatively with speed at -0.6555, weight correlates weakly at +0.0623, and predictors are virtually uncorrelated at -0.0512—meaning no multicollinearity problem.",
            "qa": [
                ("Does r = -0.6555 prove steeper gradient causes slower speed at fixed power?", "Strictly speaking in this observational dataset, correlation reflects real outdoor pacing choices (riders push harder on climbs or coast downhill), so regression cannot isolate pure causal effects without controlled wattage measurements."),
            ],
        },
        {
            "id": 6,
            "category": "2. Linear Algebra & Design Matrices",
            "title": "Feature Matrices & Bias Intercept",
            "definition": "A feature design matrix X organizes n observations across rows and p standardized predictors across columns, prepended with a column of 1s so the regression intercept computes smoothly inside Xβ.",
            "why_used": "Packing all 840 training rides into X ∈ R^(840x3) turns linear regression equations across every cyclist into one fast vectorized BLAS dot product instead of slow Python loops.",
            "formula": r"X = \begin{bmatrix} 1 & z_{1,1} & z_{1,2} \\ 1 & z_{2,1} & z_{2,2} \\ \vdots & \vdots & \vdots \\ 1 & z_{n,1} & z_{n,2} \end{bmatrix} \in \mathbb{R}^{840 \times 3}, \qquad y = \begin{bmatrix} y_1 \\ \vdots \\ y_{840} \end{bmatrix} \in \mathbb{R}^{840}",
            "symbols": [
                ("X", "Augmented training design matrix (rows=840, cols=3)"),
                ("1 column", "Constant bias column multiplying intercept β₀"),
                ("zᵢ,₁, zᵢ,₂", "Standardized road_gradient and rider_weight for observation i"),
                ("y", "1D target vector of average_speed values (km/h)"),
            ],
            "numpy_code": (
                "def add_intercept(X: np.ndarray) -> np.ndarray:\n"
                "    return np.column_stack((np.ones(X.shape[0], dtype=np.float64), X))"
            ),
            "step_example": (
                f"For ride 1 ({ids3[0]}: grad={row0['road_gradient']}%, weight={row0['rider_weight']} kg), "
                f"raw augmented row is [1.0, {row0['road_gradient']}, {row0['rider_weight']}]. "
                f"After training scaling, standardized design row is [1.000000, {z0_g:+.6f}, {z0_w:+.6f}], "
                f"paired with target y₁ = {row0['average_speed']} km/h."
            ),
            "actual_result": f"Train design matrix X shape = {alg_std['shape']}; Test design matrix shape = [160, 3].",
            "interpretation": "Prepending the 1s column allows matrix algebra (XᵀX)⁻¹Xᵀy and gradient descent updates to solve intercept and feature slopes simultaneously.",
            "viva_script": "Our design matrix X has 840 rows and 3 columns: a leading column of ones for the intercept, plus z-scored road gradient and rider weight. This representation lets us vectorize every prediction and optimization step cleanly.",
            "qa": [
                ("What breaks if we forget the column of ones?", "The fitted plane would be forced through the origin (Speed = 0 at z = 0), destroying accuracy because average flat speed is ~29.75 km/h, not zero."),
            ],
        },
        {
            "id": 7,
            "category": "2. Linear Algebra & Design Matrices",
            "title": "Matrix Transpose",
            "definition": "The transpose Xᵀ swaps row and column indices of X so element (i, j) moves to (j, i), transforming an (840 x 3) matrix into (3 x 840).",
            "why_used": "Transposition aligns inner dimensions to form the square Gram matrix XᵀX, the cross-moment vector Xᵀy, and the vectorized MSE gradient (2/n)Xᵀ(Xβ − y).",
            "formula": r"(X^T)_{j, i} = X_{i, j}, \qquad X \in \mathbb{R}^{840 \times 3} \implies X^T \in \mathbb{R}^{3 \times 840}",
            "symbols": [
                ("Xᵀ", "Transpose of design matrix X"),
                ("(j, i)", "Row j and column i index in Xᵀ"),
            ],
            "numpy_code": (
                "x_t = X.T\n"
                "gram = x_t @ X  # (3, 840) @ (840, 3) -> (3, 3)"
            ),
            "step_example": (
                f"Taking the 2x2 slice X₂ = [[1.0, {z_g2[0]:+.4f}], [1.0, {z_g2[1]:+.4f}]]: "
                f"transposing yields X₂ᵀ = [[1.0, 1.0], [{z_g2[0]:+.4f}, {z_g2[1]:+.4f}]] (each row of Xᵀ holds one feature across all rides)."
            ),
            "actual_result": f"X_train shape = {alg_std['shape']} -> transpose shape = {alg_std['transpose_shape']}.",
            "interpretation": "In Xᵀ, every row corresponds to one predictor across all 840 riders, making dot products against error vectors instantaneous.",
            "viva_script": "Transposing swaps rows and columns, turning our 840-by-3 matrix into 3-by-840 so XᵀX contracts 840 riders down into a compact 3-by-3 system for the Normal Equation and gradient calculations.",
            "qa": [
                ("Does X.T copy all 840x3 values in NumPy?", "No, X.T returns a zero-copy strided view in O(1) time."),
            ],
        },
        {
            "id": 8,
            "category": "2. Linear Algebra & Design Matrices",
            "title": "Matrix Multiplication (XᵀX, Xᵀy, Xβ)",
            "definition": "Matrix multiplication AB computes dot products between rows of A (m x k) and columns of B (k x p), producing an (m x p) matrix.",
            "why_used": "Every linear algebra operation in OLS—forward predictions Xβ, Gram matrix XᵀX, right-hand vector Xᵀy, SVD reconstruction, and gradient calculation—reduces to matrix multiplication.",
            "formula": r"(AB)_{i, j} = \sum_{k} A_{i, k} B_{k, j}, \qquad \hat{y} = X\beta, \quad G = X^T X",
            "symbols": [
                ("G = XᵀX", "Symmetric 3×3 Gram matrix summing inner products across all 840 rows"),
                ("Xβ", "Predicted speed vector (840,) from weights β"),
            ],
            "numpy_code": (
                "gram = X_arr.T @ X_arr   # (3, 3)\n"
                "rhs = X_arr.T @ y_arr    # (3,)\n"
                "predictions = X_arr @ beta"
            ),
            "step_example": (
                f"For 2x2 slice X₂, Gram entry (1,1) = 1² + 1² = 2.0; off-diagonal (1,2) = {z_g2[0]:+.4f} + {z_g2[1]:+.4f} = {np.sum(z_g2):+.4f}; "
                f"entry (2,2) = ({z_g2[0]:.4f})² + ({z_g2[1]:.4f})² = {np.sum(z_g2**2):.4f}."
            ),
            "actual_result": (
                f"Gram shape = {alg_std['gram_shape']}. Using final β_std = [{sc[0]:.4f}, {sc[1]:.4f}, {sc[2]:.4f}], "
                f"X @ β predicts {row0['observation_id']} speed = {sc[0] + sc[1]*z0_g + sc[2]*z0_w:.4f} km/h (actual {row0['average_speed']} km/h)."
            ),
            "interpretation": "Matrix multiplication compresses O(n) dataset sums into small 3x3 linear algebra objects that solve in microseconds.",
            "viva_script": "We use NumPy's `@` operator everywhere: XᵀX builds the 3-by-3 Normal Equation matrix, Xᵀy aligns predictors with speed targets, and Xβ produces all predictions in one vectorized step.",
            "qa": [
                ("What is the time complexity of computing XᵀX and solving (XᵀX)⁻¹?", "Forming XᵀX takes O(n p²) = O(840 * 9) operations and solving the 3x3 system takes O(p³) = O(27) operations."),
            ],
        },
        {
            "id": 9,
            "category": "2. Linear Algebra & Design Matrices",
            "title": "Matrix Determinant (det XᵀX)",
            "definition": "The determinant of a square matrix measures the signed volume scaling factor of its linear transformation; a non-zero determinant guarantees the matrix is invertible.",
            "why_used": "We compute det(XᵀX) on both raw and standardized design matrices to verify non-singularity before solving the Normal Equation.",
            "formula": r"\det(G) = \prod_{i=1}^{3} \sigma_i(X)^2, \qquad \det(X^T X) > 0 \iff X^T X \text{ invertible}",
            "symbols": [
                ("det(G)", "Determinant of square 3×3 Gram matrix G = XᵀX"),
                ("σᵢ(X)", "i-th singular value of design matrix X"),
            ],
            "numpy_code": "gram_det = float(np.linalg.det(X.T @ X))",
            "step_example": (
                f"For 2x2 Gram matrix G₂ = [[{G2[0,0]:.1f}, {G2[0,1]:.4f}], [{G2[1,0]:.4f}, {G2[1,1]:.6f}]]: "
                f"det = ({G2[0,0]:.1f})({G2[1,1]:.6f}) - ({G2[0,1]:.4f})² = {det2:.6f} > 0."
            ),
            "actual_result": (
                f"Standardized det(XᵀX) = {alg_std['gram_determinant']:,.4f}; "
                f"Raw det(XᵀX) = {alg_raw['gram_determinant']:,.4f} (strictly positive in both cases)."
            ),
            "interpretation": "A strictly positive determinant confirms the Normal Equation has a unique global minimum; scaling keeps condition number tiny (κ = 1.0526 vs 553.37 raw).",
            "viva_script": "Checking det(XᵀX) confirms invertibility. Both matrices have positive determinants, and standardizing reduces condition number κ(X) from 553.37 down to 1.0526, making the 3-by-3 solve numerically rock-solid.",
            "qa": [
                ("Why not check det(X) directly on the 840x3 matrix X?", "Determinants are defined strictly on square matrices; because X is 840x3 rectangular, we inspect the square 3x3 Gram matrix XᵀX."),
            ],
        },
        {
            "id": 10,
            "category": "2. Linear Algebra & Design Matrices",
            "title": "Matrix Rank",
            "definition": "The rank of a matrix is the number of linearly independent columns (or rows), representing the true dimensionality spanned by its features.",
            "why_used": "Verifying full column rank (rank(X) = 3) proves no feature is a redundant linear combination of others, ensuring parameter identifiability.",
            "formula": r"\operatorname{rank}(X) = \#\{\sigma_i(X) > \epsilon\}, \qquad \text{Full column rank} \iff \operatorname{rank}(X) = p + 1",
            "symbols": [
                ("rank(X)", "Count of non-zero singular values above numerical tolerance ε"),
                ("p + 1", "Number of columns in augmented design matrix (1 intercept + 2 features = 3)"),
            ],
            "numpy_code": (
                "rank = int(np.linalg.matrix_rank(X))\n"
                "is_full_rank = (rank == X.shape[1])"
            ),
            "step_example": (
                f"Checking singular values of standardized X (n=840): [{alg_std['singular_values'][0]:.4f}, "
                f"{alg_std['singular_values'][1]:.4f}, {alg_std['singular_values'][2]:.4f}]. All 3 exceed tolerance, so rank = 3."
            ),
            "actual_result": (
                f"rank(X_raw) = {alg_raw['rank']}/3 (full rank: {alg_raw['is_full_column_rank']}); "
                f"rank(X_std) = {alg_std['rank']}/3 (full rank: {alg_std['is_full_column_rank']})."
            ),
            "interpretation": "Intercept, road gradient, and rider weight are genuinely linearly independent predictors; each contributes a distinct axis to the regression surface.",
            "viva_script": "Matrix rank equals 3 out of 3 columns—full column rank—proving zero perfect multicollinearity between road gradient, rider weight, and the intercept.",
            "qa": [
                ("What happens to OLS coefficients if rank(X) < p + 1?", "Infinitely many coefficient vectors yield identical predictions, (XᵀX) becomes singular, and we must fall back to the SVD minimum-norm pseudoinverse."),
            ],
        },
        {
            "id": 11,
            "category": "2. Linear Algebra & Design Matrices",
            "title": "Normal Equation Derivation",
            "definition": "The Normal Equation solves Ordinary Least Squares analytically in closed form by setting the gradient of total squared residual error equal to zero.",
            "why_used": "It serves as our exact closed-form baseline and was selected as the final production solver because 3x3 inversion is exact and takes 31 microseconds.",
            "formula": r"S(\beta) = (y - X\beta)^T(y - X\beta) \implies \frac{\partial S}{\partial \beta} = -2X^T y + 2X^T X \beta = 0 \implies \hat{\beta} = (X^T X)^{-1} X^T y",
            "symbols": [
                ("S(β)", "Residual Sum of Squares objective minimized by OLS"),
                ("β̂", "Unique global optimal coefficient vector [β₀, β₁, β₂]"),
                ("(XᵀX)⁻¹", "Inverse of the 3×3 Gram matrix"),
            ],
            "numpy_code": (
                "def fit_normal_equation(X: np.ndarray, y: np.ndarray) -> np.ndarray:\n"
                "    gram = X.T @ X\n"
                "    rhs = X.T @ y\n"
                "    return np.linalg.solve(gram, rhs)"
            ),
            "step_example": (
                f"Standardized solution gives β̂_std = [{sc[0]:.6f}, {sc[1]:.6f}, {sc[2]:.6f}]. "
                f"Converting to physical units via β_j = β_std_j / σ_j and β₀ = β_std_0 - Σ β_std_j μ_j / σ_j yields "
                f"grad slope = {sc[1]:.6f} / {s_g:.6f} = {oc['road_gradient']:.6f} km/h per %; "
                f"weight slope = {sc[2]:.6f} / {s_w:.6f} = {oc['rider_weight']:.6f} km/h per kg."
            ),
            "actual_result": (
                f"Speed = {oc['intercept']:.6f} - {abs(oc['road_gradient']):.6f} * Gradient + {oc['rider_weight']:.6f} * Weight "
                f"(solved in 0.000031 s; Train MSE = 44.290893, Test R² = 0.496097)."
            ),
            "interpretation": "In one direct matrix solve, Normal Equation finds the exact optimal plane minimizing squared error on the training cohort.",
            "viva_script": "Setting the matrix derivative of squared error to zero gives XᵀXβ = Xᵀy. Using np.linalg.solve avoids noisy learning-rate searches and finds the exact global minimum in 31 microseconds.",
            "qa": [
                ("Why use np.linalg.solve(XᵀX, Xᵀy) instead of explicitly computing np.linalg.inv(XᵀX) @ Xᵀy?", "np.linalg.solve uses LU factorization directly, which is both faster and more numerically accurate than forming an explicit matrix inverse."),
            ],
        },
    ]
