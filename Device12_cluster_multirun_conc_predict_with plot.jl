using DataFrames
using CSV
using XLSX
using LsqFit
using Statistics
using DecisionTree
using StatsModels
using GLM
using Random
using LinearAlgebra
using Plots

# ============================================================
# HELPER: linear intercept (IDENTICO AL CODICE DI TRAINING)
# ============================================================

function linear_intercept(x, y)
    if length(x) != length(y) || length(x) < 3
        error("Insufficient or inconsistent data for linear intercept.")
    end

    idx_max = argmax(y)
    idx_range = max(1, idx_max-2):min(length(x), idx_max+2)

    x_seg = x[idx_range]
    y_seg = y[idx_range]

    coeff = [ones(length(x_seg)) x_seg] \ y_seg

    if !all(isfinite, coeff) || abs(coeff[2]) < 1e-12
        error("Unstable linear fit for Vth.")
    end

    return -coeff[1] / coeff[2]
end

# ============================================================
# HELPER: clean parsing & ppm extraction (IDENTICO AL TRAINING)
# ============================================================

function parse_number(x)
    if x === missing
        return NaN
    end
    if x isa Number
        return Float64(x)
    end
    s = replace(string(x), "," => ".")
    if s == "missing" || isempty(strip(s))
        return NaN
    end
    try
        return parse(Float64, s)
    catch
        return NaN
    end
end

function extract_ppm(filename)
    m = match(r"NH3[_\s]*(\d+\.?\d*)", filename)
    if m !== nothing
        return parse(Float64, m.captures[1])
    else
        return NaN
    end
end

# ============================================================
# HELPER: extract transfer curve from XLSX at fixed Vds
# ============================================================

function extract_transfer_curve(file_path; target_vds::Float64 = 1.0, tol::Float64 = 1e-3)
    xf = XLSX.readxlsx(file_path)

    transfer_data = DataFrame(
        Vgs = Float64[],
        Vds = Float64[],
        Ids = Float64[]
    )

    for sheet_name in XLSX.sheetnames(xf)
        m = match(r"Output_(-?\d+(?:\.\d+)?)V", sheet_name)
        if m === nothing
            println("  Cannot identify Vgs in sheet: ", sheet_name)
            continue
        end

        Vgs_value = parse(Float64, m.captures[1])
        sheet = xf[sheet_name]
        raw_data = XLSX.getdata(sheet, "A1:F202")

        if size(raw_data, 1) < 202 || size(raw_data, 2) < 6
            println("  Incomplete sheet: ", sheet_name)
            continue
        end

        Vds = parse_number.(raw_data[2:202, 3])
        Ids = parse_number.(raw_data[2:202, 4])

        valid_indices = findall(
            i -> isfinite(Vds[i]) &&
                 isfinite(Ids[i]) &&
                 abs(Vds[i] - target_vds) <= tol,
            eachindex(Vds)
        )

        if isempty(valid_indices)
            println("  Warning: Vds = $(target_vds) V not found in sheet: ", sheet_name)
            continue
        end

        idx = valid_indices[argmin(abs.(Vds[valid_indices] .- target_vds))]

        push!(transfer_data, (
            Vgs_value,
            Vds[idx],
            Ids[idx]
        ))
    end

    sort!(transfer_data, [:Vgs, :Vds])
    println("  Extracted transfer points at Vds = $(target_vds) V: ", nrow(transfer_data))
    return transfer_data
end

# ============================================================
# FEATURE EXTRACTION (COERENTE CON IL TRAINING + ORDINAMENTO CSV)
# ============================================================

const N_FEATURES = 11
const FEATURE_NAMES = [
    "I_on", "I_off", "Vth", "K_fit", "I_max_fit",
    "P_pos", "P_neg", "SS", "mu_index_scaled", "is_negative", "Vgs_est_mean"
]

function extract_features(file_path; is_training::Bool = true)
    is_xlsx = endswith(lowercase(file_path), ".xlsx")
    is_csv  = endswith(lowercase(file_path), ".csv")

    if is_csv
        df_csv = CSV.read(file_path, DataFrame)

        if nrow(df_csv) <= 2 || ncol(df_csv) < 6
            println("  Empty or invalid CSV. Skipping.")
            return nothing
        end

        data = DataFrame(
            Idx  = 1:nrow(df_csv),
            Time = parse_number.(df_csv[:, 2]),
            Vds  = parse_number.(df_csv[:, 3]),
            Ids  = parse_number.(df_csv[:, 4]),
            Vgs  = parse_number.(df_csv[:, 5]),
            Igs  = parse_number.(df_csv[:, 6])
        )

    elseif is_xlsx
        target_vds = occursin("minus", lowercase(basename(file_path))) ? -1.0 : 1.0
        transfer_data = extract_transfer_curve(file_path; target_vds = target_vds)

        if nrow(transfer_data) < 6
            println("  Too few valid measurements in XLSX (< 6). Skipping.")
            return nothing
        end

        data = DataFrame(
            Idx  = 1:nrow(transfer_data),
            Time = fill(NaN, nrow(transfer_data)),
            Vds  = transfer_data.Vds,
            Ids  = transfer_data.Ids,
            Vgs  = transfer_data.Vgs,
            Igs  = fill(NaN, nrow(transfer_data))
        )
    else
        println("  Unsupported file format: ", basename(file_path))
        return nothing
    end

    valid = isfinite.(data.Ids) .&
            isfinite.(data.Vgs) .&
            isfinite.(data.Vds)

    Ids_clean = data.Ids[valid]
    Vgs_clean = data.Vgs[valid]
    Vds_clean = data.Vds[valid]

    min_pts = is_xlsx ? 6 : 10
    if length(Ids_clean) < min_pts
        println("  Too few valid points (< $(min_pts)). Skipping.")
        return nothing
    end

    if length(unique(Vgs_clean)) < 2
        println("  Vgs is constant. Not a reconstructed transfer curve. Skipping.")
        return nothing
    end

    # Ordinamento esplicito per Vgs (garantisce coerenza tra CSV e XLSX)
    perm = sortperm(Vgs_clean)
    Vgs_clean = Vgs_clean[perm]
    Ids_clean = Ids_clean[perm]
    Vds_clean = Vds_clean[perm]

    # Flag di configurazione (metadati da filename)
    is_minus = occursin("minus", lowercase(basename(file_path)))

    # 1. KEY PARAMETERS (mantengono la convenzione di segno del training)
    I_on  = maximum(Ids_clean)
    I_off = minimum(Ids_clean)
    P_pos = mean(Ids_clean .> 0)
    P_neg = mean(Ids_clean .< 0)

    # 2. ROBUST gm CALCULATION (normalizzazione segno per configurazione minus)
    Ids_for_gm = is_minus ? -Ids_clean : Ids_clean
    dIds = diff(Ids_for_gm)
    dVgs = diff(Vgs_clean)
    Vgs_mid = (Vgs_clean[1:end-1] .+ Vgs_clean[2:end]) ./ 2

    valid_step = abs.(dVgs) .> 1e-9
    gm_raw = dIds[valid_step] ./ dVgs[valid_step]
    Vgs_gm_raw = Vgs_mid[valid_step]

    valid_gm = isfinite.(gm_raw)
    gm_clean = gm_raw[valid_gm]
    Vgs_gm_clean = Vgs_gm_raw[valid_gm]

    if length(gm_clean) < 5
        println("  Insufficient valid points for transconductance. Skipping.")
        return nothing
    end

    Vth = 0.0
    try
        Vth = linear_intercept(Vgs_gm_clean, gm_clean)
    catch
        println("  Vth calculation failed. Skipping.")
        return nothing
    end

    # 3. LANGMUIR FITTING (maschera unificata Vgs >= 0)
    langmuir_model(x, p) = p[1] .* (1 .- exp.(-p[2] .* x))
    mask_fit = Vgs_clean .>= 0

    if sum(mask_fit) < 3
        println("  Not enough non-negative Vgs points for Langmuir fit. Skipping.")
        return nothing
    end

    Ids_fit = is_minus ? -Ids_clean[mask_fit] : Ids_clean[mask_fit]
    p0 = [max(maximum(Ids_fit), eps(Float64)), 0.1]
    fit_result = nothing
    try
        fit_result = curve_fit(langmuir_model, Vgs_clean[mask_fit], Ids_fit, p0; lower=[0.0, 0.0])
    catch e
        println("  Langmuir fit failed: ", e)
        return nothing
    end

    I_max_fit = coef(fit_result)[1]
    K_fit     = coef(fit_result)[2]

    if !is_training
        println("  [DEBUG Langmuir] I_max_fit = $(I_max_fit) | K_fit = $(K_fit)")
    end

    # 4. LANGMUIR-DERIVED GATE-VOLTAGE ESTIMATE
    eps_val = 1e-12
    if !isfinite(K_fit) || abs(K_fit) <= eps_val || !isfinite(I_max_fit) || abs(I_max_fit) <= eps_val
        println("  Invalid Langmuir parameters. Skipping file.")
        return nothing
    end

    Vgs_est = similar(Ids_clean)
    for i in eachindex(Ids_clean)
        val_id = is_minus ? -Ids_clean[i] : Ids_clean[i]
        ratio = clamp(val_id / I_max_fit, eps_val, 1 - eps_val)
        Vgs_est[i] = -(1 / K_fit) * log(1 - ratio)
    end
    Vgs_est_mean = mean(Vgs_est)

    # 5. SUBTHRESHOLD SWING (SS)
    valid_ss = abs.(Ids_clean) .> 0
    Vgs_ss = Vgs_clean[valid_ss]
    Ids_ss = abs.(Ids_clean[valid_ss])

    if length(Ids_ss) <= 2
        println("  Insufficient points for Subthreshold Swing. Skipping.")
        return nothing
    end

    logIds = log10.(Ids_ss)
    dlogI  = diff(logIds)
    dVgs_ss = diff(Vgs_ss)

    valid_ss_step = abs.(dlogI) .> 1e-12
    SS_local = dVgs_ss[valid_ss_step] ./ dlogI[valid_ss_step]
    SS_local = SS_local[isfinite.(SS_local)]

    if isempty(SS_local)
        println("  Invalid Subthreshold Swing. Skipping.")
        return nothing
    end
    SS = median(abs.(SS_local))

    # 6. EFFECTIVE MOBILITY INDEX (proxy feature in V^-1, scalata di 10^4)
    # Nota dimensionale: Cox_proxy = |I_max_fit| / max|Vgs| ha unità [A/V] (non F/m^2),
    # pertanto mu = gm_max * L / (W * Cox_proxy * Vds) ha dimensioni di [V^-1].
    # Il fattore 1e4 è un puro riscalamento numerico per coerenza con il training.
    W = 100e-6
    L = 10e-6

    Cox_proxy = abs(I_max_fit) / (maximum(abs.(Vgs_clean)) + 1e-12)
    Vds_mean = mean(abs.(Vds_clean))
    gm_max = maximum(gm_clean)

    if Cox_proxy <= 0 || Vds_mean <= 0
        println("  Invalid Cox_proxy or Vds for mobility index calculation. Skipping.")
        return nothing
    end

    mu = gm_max * L / (W * Cox_proxy * Vds_mean)
    mu_index_scaled = mu * 1e4

    # 7. FINAL FEATURE VECTOR (11 FEATURES)
    is_negative = is_minus ? 1.0 : 0.0

    features = [
        I_on,
        I_off,
        Vth,
        K_fit,
        I_max_fit,
        P_pos,
        P_neg,
        SS,
        mu_index_scaled,
        is_negative,
        Vgs_est_mean
    ]

    if length(features) != N_FEATURES || !all(isfinite, features)
        println("  Invalid or non-finite features. Skipping file.")
        return nothing
    end

    return features
end

# ============================================================
# HELPER: STIMA DISPERSIONE RANDOM FOREST (200 ALBERI)
# ============================================================

function predict_rf_with_dispersion(model_rf, feat_row::Matrix{Float64})
    trees = model_rf.ensemble.trees
    n_t = length(trees)
    tree_preds = Vector{Float64}(undef, n_t)
    x_vec = vec(feat_row)

    for i in 1:n_t
        tree_preds[i] = DecisionTree.apply_tree(trees[i], x_vec)
    end

    mean_pred = mean(tree_preds)
    std_pred  = std(tree_preds)
    q05       = quantile(tree_preds, 0.05)
    q95       = quantile(tree_preds, 0.95)

    return mean_pred, std_pred, q05, q95
end

# ============================================================
# HELPER: SENSIBILITÀ BOOTSTRAP PER LINEAR REGRESSION (DIAGNOSTICA)
# ============================================================

function predict_lin_bootstrap_sensitivity(X_train::Matrix{Float64}, y_train::Vector{Float64}, feat_row::Matrix{Float64}; n_boot::Int = 500)
    n, p = size(X_train)

    X_aug = hcat(ones(n), float.(X_train))
    beta_full = pinv(X_aug) * y_train
    x_new_aug = hcat(1.0, float.(feat_row))
    point_pred = (x_new_aug * beta_full)[1]

    y_hat_tr = X_aug * beta_full
    dof = max(1, n - rank(X_aug))
    sigma_res = sqrt(sum((y_train .- y_hat_tr).^2) / dof)

    boot_preds = Float64[]
    for _ in 1:n_boot
        idx = rand(1:n, n)
        Xb = X_aug[idx, :]
        yb = y_train[idx]
        beta_b = pinv(Xb) * yb
        pred_b = (x_new_aug * beta_b)[1] + randn() * sigma_res
        if isfinite(pred_b)
            push!(boot_preds, pred_b)
        end
    end

    if length(boot_preds) < 10
        return point_pred, NaN, NaN, NaN
    end

    return point_pred, std(boot_preds), quantile(boot_preds, 0.025), quantile(boot_preds, 0.975)
end

# ============================================================
# HELPER: CONTROLLO ESTRAPOLAZIONE RISPETTO AL TRAINING
# ============================================================

function check_extrapolation(X_train::Matrix{Float64}, feat::Vector{Float64})
    out_details = String[]
    for j in 1:N_FEATURES
        col_min = minimum(X_train[:, j])
        col_max = maximum(X_train[:, j])
        val = feat[j]
        if val < col_min || val > col_max
            push!(out_details, "$(FEATURE_NAMES[j]) ($(round(val, sigdigits=3)) vs [$(round(col_min, sigdigits=3)), $(round(col_max, sigdigits=3))])")
        end
    end
    flag = isempty(out_details) ? "NO" : "YES ($(length(out_details)) features)"
    details_str = isempty(out_details) ? "None" : join(out_details, "; ")
    return flag, details_str
end

# ============================================================
# HELPER: GENERAZIONE FIGURA 3.6 (COMPARISON & DISPERSION PLOT)
# ============================================================

function plot_prediction_comparison(
    pred_rf::Float64,
    rf_std::Float64,
    pred_lin::Float64,
    lin_low::Float64,
    lin_high::Float64,
    y_train::Vector{Float64},
    save_path::String;
    loco_mae_rf::Float64 = 16.8
)
    y_min_tr = minimum(y_train)
    y_max_tr = maximum(y_train)
    y_mean_tr = round(mean(y_train), digits=1)

    p = plot(
        xlims = (0.3, 2.7),
        ylims = (-8, 62),
        xticks = ([1.0, 2.0], [
            "Random Forest\n(B = 200, depth = 6)",
            "Linear Regression\n(SVD on 11 features)"
        ]),
        ylabel = "Predicted NH₃ Concentration (ppm)",
        legend = :bottomright,
        legendfontsize = 7,
        guidefontsize = 9,
        tickfontsize = 8,
        grid = :y,
        gridalpha = 0.3,
        framestyle = :box,
        size = (650, 420)
    )

    plot!(
        p,
        [0.3, 2.7],
        [y_max_tr, y_max_tr],
        fillrange = [y_min_tr, y_min_tr],
        fillalpha = 0.12,
        fillcolor = :dodgerblue,
        linealpha = 0.0,
        label = "Training concentration range ($(Int(y_min_tr))–$(Int(y_max_tr)) ppm)"
    )

    hline!(
        p,
        [y_mean_tr],
        linestyle = :dot,
        color = :gray40,
        linewidth = 1.5,
        label = "Training mean baseline ($(y_mean_tr) ppm)"
    )

    scatter!(
        p,
        [2.0],
        [pred_lin],
        markershape = :rect,
        markersize = 7,
        color = :darkorange2,
        markerstrokewidth = 0,
        label = "Linear Regression ($(round(pred_lin, digits=2)) ppm; 95% bootstrap spread: [$(Int(round(lin_low))), $(Int(round(lin_high)))] ppm)"
    )

    plot!(
        p,
        [1.0, 1.0],
        [pred_rf - loco_mae_rf, pred_rf + loco_mae_rf],
        color = :steelblue3,
        linewidth = 1.4,
        label = "LOCO MAE reference (±$(loco_mae_rf) ppm)"
    )
    plot!(p, [0.95, 1.05], [pred_rf - loco_mae_rf, pred_rf - loco_mae_rf], color = :steelblue3, linewidth = 1.4, label = "")
    plot!(p, [0.95, 1.05], [pred_rf + loco_mae_rf, pred_rf + loco_mae_rf], color = :steelblue3, linewidth = 1.4, label = "")

    scatter!(
        p,
        [1.0],
        [pred_rf],
        yerror = [rf_std],
        markershape = :circle,
        markersize = 6,
        color = :royalblue3,
        markerstrokecolor = :royalblue3,
        linewidth = 2.2,
        label = "Random Forest ($(round(pred_rf, digits=2)) ± $(round(rf_std, digits=2)) ppm, tree std)"
    )

    annotate!(
        p,
        0.62,
        pred_rf + 3.0,
        text("$(round(pred_rf, digits=2)) ppm\n(±$(round(rf_std, digits=2)) tree std)", 8, :bold, :royalblue3)
    )
    annotate!(
        p,
        2.0,
        pred_lin + 6.5,
        text("$(round(pred_lin, digits=2)) ppm\n(high bootstrap spread)", 8, :bold, :darkorange3)
    )

    display(p)
    savefig(p, save_path)
    println("  -> Comparison & dispersion plot saved to: ", save_path)
end

# ============================================================
# 1. PATHS SETUP
# ============================================================

folder_train   = raw"C:\Users\125136454\OneDrive - University College Cork\Desktop\vdati"
folder_predict = raw"C:\Users\125136454\OneDrive - University College Cork\Desktop\vdati\pred"

if !isdir(folder_train)
    error("Training folder not found: " * folder_train)
end
if !isdir(folder_predict)
    error("Prediction folder not found: " * folder_predict)
end

# ============================================================
# 2. LOAD TRAINING DATA
# ============================================================

println("====================================================")
println("STEP 1: LOADING & EXTRACTING TRAINING DATA")
println("====================================================")

files_train = filter(f -> endswith(lowercase(f), ".csv") &&
                          !occursin("output", lowercase(basename(f))),
                     readdir(folder_train, join=true))

println("Candidate training CSV files found: ", length(files_train))

X_train_list = Vector{Vector{Float64}}()
y_train_list = Float64[]

for file_path in files_train
    ppm = extract_ppm(basename(file_path))
    if isnan(ppm)
        println("  Skipping (no ppm in filename): ", basename(file_path))
        continue
    end

    feat = extract_features(file_path; is_training = true)
    if feat === nothing
        continue
    end

    push!(X_train_list, feat)
    push!(y_train_list, ppm)
    println("  OK: ", basename(file_path), " => ", ppm, " ppm")
end

if length(X_train_list) < 2
    error("Not enough valid training files. Need at least 2.")
end

X_train = permutedims(hcat(X_train_list...))
y_train = Float64.(y_train_list)

println("\nTraining set ready: $(size(X_train, 1)) samples, $(size(X_train, 2)) features")

# ============================================================
# 3. TRAIN MODELS
# ============================================================

println("\n====================================================")
println("STEP 2: TRAINING MODELS")
println("====================================================")

Random.seed!(1234)

model_rf = RandomForestRegressor(n_trees = 200, max_depth = 6)
DecisionTree.fit!(model_rf, X_train, y_train)
println("Random Forest trained (n_trees=200, max_depth=6).")

X_aug = hcat(ones(size(X_train, 1)), X_train)
beta_lin = pinv(X_aug) * y_train
println("Linear Regression trained using SVD pseudoinverse.")

# ============================================================
# 4. PREDICT ON UNKNOWN FILES + DISPERSION & PLOT
# ============================================================

println("\n====================================================")
println("STEP 3: PREDICTING ON UNKNOWN FILES")
println("====================================================")

files_predict = filter(f -> (endswith(lowercase(f), ".xlsx") || endswith(lowercase(f), ".csv")) &&
                            !startswith(basename(f), "~\$") &&
                            !startswith(lowercase(basename(f)), "output_") &&
                            basename(f) != "Predictions_Summary.xlsx",
                       readdir(folder_predict, join=true))

println("Files to predict found: ", length(files_predict))

if isempty(files_predict)
    println("No prediction files found in: ", folder_predict)
else
    results = DataFrame(
        File                  = String[],
        RF_ppm                = Float64[],
        RF_tree_std_ppm       = Float64[],
        RF_90pct_Tree_Range   = String[],
        Lin_ppm               = Float64[],
        Lin_boot_std_ppm      = Float64[],
        Lin_95pct_Boot_Spread = String[],
        Langmuir_Vgs_est_V    = Float64[],
        Extrapolation_Flag    = String[],
        Out_Of_Range_Details  = String[]
    )

    for file_path in files_predict
        println("\nPredicting: ", basename(file_path))
        feat = nothing
        try
            feat = extract_features(file_path; is_training = false)
        catch e
            println("  Error reading/processing file $(basename(file_path)): ", e)
            continue
        end

        if feat === nothing
            println("  Skipping due to invalid features: ", basename(file_path))
            continue
        end

        feat_row = reshape(feat, 1, :)

        # 1. Random Forest + Tree Dispersion (200 alberi)
        pred_rf, rf_std, rf_q05, rf_q95 = predict_rf_with_dispersion(model_rf, feat_row)
        rf_range_str = "[$(round(rf_q05, digits=2)), $(round(rf_q95, digits=2))]"

        # 2. Linear Regression (SVD + Bootstrap sensitivity diagnostic)
        x_new_aug = hcat(1.0, feat_row)
        pred_lin_svd = (x_new_aug * beta_lin)[1]
        _, lin_std, lin_low, lin_high = predict_lin_bootstrap_sensitivity(X_train, y_train, feat_row; n_boot = 500)
        lin_range_str = "[$(round(lin_low, digits=2)), $(round(lin_high, digits=2))]"

        # 3. Controllo Estrapolazione
        extrap_flag, extrap_details = check_extrapolation(X_train, feat)

        # 4. Langmuir-derived gate-voltage estimate (Feature 11)
        langmuir_vgs_est = feat[11]

        push!(results, (
            File                  = basename(file_path),
            RF_ppm                = round(pred_rf, digits=2),
            RF_tree_std_ppm       = round(rf_std, digits=2),
            RF_90pct_Tree_Range   = rf_range_str,
            Lin_ppm               = round(pred_lin_svd, digits=2),
            Lin_boot_std_ppm      = round(lin_std, digits=2),
            Lin_95pct_Boot_Spread = lin_range_str,
            Langmuir_Vgs_est_V    = round(langmuir_vgs_est, digits=6),
            Extrapolation_Flag    = extrap_flag,
            Out_Of_Range_Details  = extrap_details
        ))

        println("  -> Random Forest       : $(round(pred_rf, digits=2)) ± $(round(rf_std, digits=2)) ppm  (90% tree range: $(rf_range_str))")
        println("  -> Linear Reg (SVD)    : $(round(pred_lin_svd, digits=2)) ± $(round(lin_std, digits=2)) ppm  (95% boot spread: $(lin_range_str))")
        println("  -> Langmuir Vgs_est    : $(round(langmuir_vgs_est, digits=6)) V (uncalibrated)")
        println("  -> Extrapolation       : $(extrap_flag)")
        if extrap_flag != "NO"
            println("     Out of range        : $(extrap_details)")
        end

        # 5. Genera e salva il grafico di confronto (Fig. 3.6)
        nome_base = splitext(basename(file_path))[1]
        plot_path = joinpath(folder_predict, "$(nome_base)_Prediction_Comparison.png")
        plot_prediction_comparison(
            pred_rf, rf_std, pred_lin_svd, lin_low, lin_high, y_train, plot_path;
            loco_mae_rf = 16.8
        )
    end

    println("\n====================================================")
    println("FINAL PREDICTION SUMMARY")
    println("====================================================")
    println(results)

    out_pred_path = joinpath(folder_predict, "Predictions_Summary.xlsx")
    XLSX.writetable(out_pred_path, overwrite = true, "Predictions" => results)
    println("\nPredictions saved to: ", out_pred_path)
end
