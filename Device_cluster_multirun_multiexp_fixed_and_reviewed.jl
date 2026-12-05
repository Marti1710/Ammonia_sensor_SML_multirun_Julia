using DataFrames
using CSV
using XLSX
using Plots
using LsqFit
using Clustering
using Statistics
using DecisionTree
using Random
using GLM
using StatsModels

# ============================================================
# HELPER: linear intercept (for Vth)
# ============================================================

function linear_intercept(x, y)
    idx_max = argmax(y)
    idx_range = max(1, idx_max-2):min(length(x), idx_max+2)
    x_seg = x[idx_range]
    y_seg = y[idx_range]
    coeff = [ones(length(x_seg)) x_seg] \ y_seg
    return -coeff[1] / coeff[2]
end

# ============================================================
# Function: clean parsing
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

# ============================================================
# 1. READ EXCEL FILES
# ============================================================

folder_path = raw"C:\Users\125136454\OneDrive - University College Cork\Desktop\vdati"

plots_dir = joinpath(folder_path, "grafici_output")
mkpath(plots_dir)

files = filter(f -> endswith(lowercase(f), ".csv") && !occursin("output", lowercase(basename(f))),
               readdir(folder_path, join=true))


println("Number of files found = ", length(files))

function extract_ppm(filename)
    m = match(r"NH3[_\s]*(\d+\.?\d*)", filename)
    if m !== nothing
        return parse(Float64, m.captures[1])
    else
        return NaN
    end
end

# ============================================================
# GLOBAL DATASET
# ============================================================

const N_FEATURES = 11

X_total = Array{Float64,2}(undef, 0, N_FEATURES)
y_total = Float64[]
group_id = Float64[]
sample_id = String[]

# ============================================================
# LOOP OVER ALL FILES
# ============================================================

for file_path in files

    global X_total, y_total

    println()
    println("====================================================")
    println("Processing file:")
    println(file_path)
     df_csv = CSV.read(file_path, DataFrame)

    if nrow(df_csv) <= 2 || ncol(df_csv) < 6
        println("Empty or invalid CSV. Skipping.")
        println("SKIPPED: insufficient valid points")
        continue
    end

    data = DataFrame(
        Idx  = 1:nrow(df_csv),
        Time = parse_number.(df_csv[:, 2]),
        Vds  = parse_number.(df_csv[:, 3]),
        Ids  = parse_number.(df_csv[:, 4]),
        Vgs  = parse_number.(df_csv[:, 5]),
        Igs  = parse_number.(df_csv[:, 6])
    )

    println("Uploaded data: $(nrow(data)) data points")
    println("NaN in Ids = ", count(isnan, data.Ids))


        valid = .!isnan.(data.Ids) .&& .!isnan.(data.Vgs)
        Ids_clean = data.Ids[valid]
        Vgs_clean = data.Vgs[valid]
                valid = .!isnan.(data.Ids) .&& .!isnan.(data.Vgs)
        Ids_clean = data.Ids[valid]
        Vgs_clean = data.Vgs[valid]

        if std(Vgs_clean) == 0
            println("Vgs è costante (curva di uscita, non transfer). Salto il file.")
            continue
        end


        if length(Ids_clean) < 10
            println("Too few valid points. Skipping.")
            continue
        end

        # ============================================================
        # 3. KEY PARAMETERS
        # ============================================================

        I_on = maximum(Ids_clean)
        I_off = minimum(Ids_clean)

        P_pos = mean(Ids_clean .> 0)
        P_neg = mean(Ids_clean .< 0)

        println()
        println("=== STATISTICS ===")
        println("P_pos (%) = $(round(P_pos*100, digits=2))")
        println("P_neg (%) = $(round(P_neg*100, digits=2))")

        # ============================================================
        # 4. gm CALCULATION
        # ============================================================

        gm = diff(Ids_clean) ./ (diff(Vgs_clean) .+ 1e-12)
        Vgs_gm = (Vgs_clean[1:end-1] .+ Vgs_clean[2:end]) ./ 2

        valid_gm = .!isnan.(gm) .&& .!isinf.(gm)
        gm_clean = gm[valid_gm]
        Vgs_gm_clean = Vgs_gm[valid_gm]

        Vth = linear_intercept(Vgs_gm_clean, gm_clean)

        p2 = plot(
            Vgs_gm_clean,
            gm_clean .* 1e6,
            xlabel = "SMU-1 Gate Voltage (V)",
            ylabel = "gm (uS)",
            title  = "Transconductance gm",
            linewidth = 2,
            marker = :circle,
            legend = false,
            grid   = true
        )
        display(p2)
        nome_base = splitext(basename(file_path))[1]
        savefig(p2, joinpath(plots_dir, "$(nome_base)_1_gm.png"))

        println()
        println("=== DEVICE PARAMETERS ===")
        println("I_on = $(round(I_on*1e9, digits=2)) nA")
        println("I_off = $(round(I_off*1e9, digits=2)) nA")
        println("I_on/I_off = $(round(I_on/I_off, digits=1))")
        println("Vth = $(round(Vth, digits=3)) V")

        # ============================================================
        # 5. LANGMUIR FITTING
        # ============================================================

                idx_peak = argmax(Vgs_clean)
        mask_fit = (1:length(Vgs_clean) .<= idx_peak) .& (Vgs_clean .>= 0)

        langmuir_model(x, p) = p[1] .* (1 .- exp.(-p[2] .* x))
        p0 = [maximum(Ids_clean[mask_fit]), 0.1]

        fit_result = nothing
        try
            fit_result = curve_fit(langmuir_model, Vgs_clean[mask_fit], Ids_clean[mask_fit], p0; lower=[0.0, 0.0])

        catch e
            println("Langmuir fit failed. Skipping sheet.")
            continue
        end

        I_max_fit = coef(fit_result)[1]
        K_fit     = coef(fit_result)[2]

        println()
        println("=== LANGMUIR FITTING PARAMETERS ===")
        println("I_max = $(I_max_fit) A")
        println("K = $(K_fit) V^-1")

        Vgs_fit_range = range(minimum(Vgs_clean), maximum(Vgs_clean), length=100)
        Ids_fit_vals = langmuir_model(Vgs_fit_range, coef(fit_result))

        p3 = plot(
            Vgs_clean,
            Ids_clean .* 1e9,
            xlabel = "SMU-1 Gate Voltage (V)",
            ylabel = "SMU-1 Drain Current (A)",
            title  = "Langmuir's Law Fitting",
            linewidth = 2,
            marker    = :circle,
            label     = "Experimental data",
            grid      = true
        )
        plot!(
            p3,
            Vgs_fit_range,
            Ids_fit_vals .* 1e9,
            linewidth = 2,
            label     = "Langmuir Fit"
        )
        display(p3)
        savefig(p3, joinpath(plots_dir, "$(nome_base)_2_langmuir.png"))

        # ============================================================
        # 6. CLUSTERING (K-MEANS)
        # ============================================================

        features = Matrix(hcat(Vgs_clean, Ids_clean))'
        mu_feat    = mean(features, dims=2)
        std_feat   = std(features,  dims=2)
        std_feat[std_feat .== 0.0] .= 1.0
        features_norm = (features .- mu_feat) ./ std_feat
        replace!(features_norm, Inf => 0.0, -Inf => 0.0, NaN => 0.0)

        k = 3
        result = kmeans(features_norm, k)
        cluster = assignments(result)

        println()
        println("=== CLUSTER ANALYSIS ===")
        for c in 1:k
            idx = cluster .== c
            if sum(idx) == 0
                continue
            end
            println(
                "Cluster $c: Vgs $(minimum(Vgs_clean[idx])) - $(maximum(Vgs_clean[idx])) V, " *
                "Ids $(round(minimum(Ids_clean[idx])*1e9, digits=2)) - $(round(maximum(Ids_clean[idx])*1e9, digits=2)) nA"
            )
        end

        colors = [:blue, :orange, :red]
        p4 = plot(
            title   = "Clustering Operative Regions",
            xlabel  = "SMU-1 Gate Voltage (V)",
            ylabel  = "SMU-1 Drain Current (A)",
            grid    = true
        )
        for c in 1:k
            idx = cluster .== c
            if sum(idx) == 0
                continue
            end
            scatter!(
                p4,
                Vgs_clean[idx],
                Ids_clean[idx] .* 1e9,
                label      = "Cluster $c",
                color      = colors[c],
                markersize = 6
            )
        end
        display(p4)
        savefig(p4, joinpath(plots_dir, "$(nome_base)_3_kmeans.png"))

        # ============================================================
        # 7. STATISTICS
        # ============================================================

        P_pos = mean(Ids_clean .> 0)
        P_neg = mean(Ids_clean .< 0)
        P_pos_pct = P_pos * 100
        P_neg_pct = P_neg * 100

        println()
        println("=== CURRENT DISTRIBUTION ===")
        println("P_pos (%) = $(round(P_pos_pct, digits=2))")
        println("P_neg (%) = $(round(P_neg_pct, digits=2))")

        # ============================================================
        # 8. CONCENTRATION ESTIMATION (FROM LANGMUIR)
        # ============================================================

        eps_val = 1e-12
        C_est = similar(Ids_clean)
        for i in eachindex(Ids_clean)
            ratio = clamp(Ids_clean[i] / I_max_fit, eps_val, 1 - eps_val)
            C_est[i] = -(1 / K_fit) * log(1 - ratio)
        end

        # ============================================================
        # 9. SUBTHRESHOLD SWING (SS)
        # ============================================================

        valid_ss = abs.(Ids_clean) .> 0
        Vgs_ss = Vgs_clean[valid_ss]
        Ids_ss = abs.(Ids_clean[valid_ss])

        logIds = log10.(Ids_ss)
        dlogI = diff(logIds)
        dVgs  = diff(Vgs_ss)

        SS_local = dVgs ./ dlogI
        SS_local = SS_local[.!isnan.(SS_local) .&& .!isinf.(SS_local)]

        SS = median(abs.(SS_local))

        println()
        println("Subthreshold Swing (SS) = $(SS) V/dec")

        # ============================================================
        # 10. MOBILITY
        # ============================================================

        W = 100e-6
        L = 10e-6

        Cox = abs(I_max_fit) / (maximum(abs.(Vgs_clean)) + 1e-12)
        Vds_clean_col = data.Vds[valid]
        Vds_mean = mean(abs.(Vds_clean_col))
        gm_max = maximum(gm_clean)

        mu = gm_max * L / (W * Cox * Vds_mean)
        mu_cm2 = mu * 1e4

        println()
        println("Mobility = $(mu_cm2) cm2/Vs")

        # ============================================================
        # 11. FINAL FEATURE VECTOR (RUN-LEVEL) WITH EXPERIMENTAL CONDITION
        # ============================================================

        ppm_run = extract_ppm(file_path)

        if isnan(ppm_run)
            println("WARNING: ppm not found in file: ", file_path)
            continue
        end

        is_negative = occursin("minus", lowercase(file_path)) ? 1.0 : 0.0

        C_mean = mean(C_est)

        X_run = [
           I_on,
           I_off,
           Vth,
           K_fit,
           I_max_fit,
           P_pos,
           P_neg,
           SS,
           mu_cm2,
           is_negative,
           C_mean
        ]

        println()
        println("Final X_run size = ", length(X_run))

        # ============================================================
        # 12. APPEND RUN TO GLOBAL DATASET
        # ============================================================

        X_total = vcat(X_total, reshape(X_run, 1, :))
        push!(y_total, ppm_run)
        push!(group_id, ppm_run)
        push!(sample_id, basename(file_path))

        println()
        println("Current dataset size:")
        println("X_total = ", size(X_total))
        println("y_total = ", length(y_total))

end # end file loop


# ============================================================
# 13. FINAL CHECK
# ============================================================

println()
println("====================================================")
println("FINAL DATASET BUILT")
println("====================================================")

println("X_total size = ", size(X_total))
println("y_total size = ", length(y_total))

println("GROUP_ID SAMPLE = ", group_id[1:min(end, 10)])
println("N samples = ", length(group_id))
println("NaN count = ", count(isnan, group_id))

println("====================================================")
println("LOCO SPLIT PREPARATION")
println("====================================================")

# Remove rows with NaN targets before splitting
valid_rows = .!isnan.(y_total)
X_total = X_total[valid_rows, :]
y_total = y_total[valid_rows]
group_id = group_id[valid_rows]

println("Unique group_id = ", unique(group_id))
println("NaN in group_id = ", count(isnan, group_id))
println("Total samples = ", length(group_id))

# ============================================================
# 14. LOCO CROSS-VALIDATION (Leave-One-Concentration-Out)
# ============================================================

println()
println("====================================================")
println("LOCO CROSS-VALIDATION")
println("====================================================")

unique_conc = sort(unique(group_id))
n_folds = length(unique_conc)

println("Number of folds (concentrations) = ", n_folds)
println("Concentrations: ", unique_conc)

# Collect results per fold
r2_rf_folds   = Float64[]
r2_lin_folds  = Float64[]
mae_rf_folds  = Float64[]
mae_lin_folds = Float64[]

for (i, conc) in enumerate(unique_conc)
    let
        mask_test  = group_id .== conc
        mask_train = .!mask_test

        if sum(mask_test) == 0
            @goto continue_fold
        end

        X_train = X_total[mask_train, :]
        y_train = y_total[mask_train]
        X_test  = X_total[mask_test, :]
        y_test  = y_total[mask_test]

        println()
        println("--- Fold $i / $n_folds: test concentration = $(conc) ppm ---")
        println("Train samples = $(sum(mask_train)), Test samples = $(sum(mask_test))")

        # ----------------------------------------------------------
        # Random Forest
        # ----------------------------------------------------------

        model_rf = RandomForestRegressor(
            n_trees   = 200,
            max_depth = 6)

        DecisionTree.fit!(model_rf, X_train, y_train)
        y_pred_rf = DecisionTree.predict(model_rf, X_test)

        ss_tot_rf = sum((y_test .- mean(y_test)).^2)
        if ss_tot_rf > 0
            r2_rf = 1 - sum((y_test .- y_pred_rf).^2) / ss_tot_rf
        else
            r2_rf = NaN
        end
        mae_rf = mean(abs.(y_test .- y_pred_rf))

        println("  RF  R2 = $(round(r2_rf, digits=4)), MAE = $(round(mae_rf, digits=4))")

        # ----------------------------------------------------------
        # Linear Regression
        # ----------------------------------------------------------

        n_features = size(X_train, 2)

        # FIX 1: use float() to ensure all columns are Float64
        df_train = DataFrame(float.(X_train), Symbol.(["x$j" for j in 1:n_features]))
        df_train.y = y_train

        df_test = DataFrame(float.(X_test), Symbol.(["x$j" for j in 1:n_features]))

        # FIX 2: remove x10 duplication, keep all numeric
        formula = @formula(y ~ x1 + x2 + x3 + x4 + x5 + x6 + x7 + x8 + x9 + x10 + x11)

        r2_lin  = NaN
        mae_lin = NaN

        try
            lin_model = lm(formula, df_train)
            y_pred_lin = GLM.predict(lin_model, df_test)

            ss_tot_lin = sum((y_test .- mean(y_test)).^2)
            if ss_tot_lin > 0
                r2_lin = 1 - sum((y_test .- y_pred_lin).^2) / ss_tot_lin
            else
                r2_lin = NaN
            end
            mae_lin = mean(abs.(y_test .- y_pred_lin))
        catch e
            println("  WARNING: Linear regression failed on this fold: ", e)
        end

        println("  LIN R2 = $(round(r2_lin, digits=4)), MAE = $(round(mae_lin, digits=4))")

        # Store fold results
        push!(r2_rf_folds,   r2_rf)
        push!(r2_lin_folds,  r2_lin)
        push!(mae_rf_folds,  mae_rf)
        push!(mae_lin_folds, mae_lin)

        @label continue_fold
    end
end

# ============================================================
# 15. LOCO AGGREGATED RESULTS
# ============================================================

println()
println("====================================================")
println("LOCO AGGREGATED RESULTS")
println("====================================================")

# Filter out NaN for averaging
r2_rf_valid   = r2_rf_folds[.!isnan.(r2_rf_folds)]
r2_lin_valid  = r2_lin_folds[.!isnan.(r2_lin_folds)]
mae_rf_valid  = mae_rf_folds[.!isnan.(mae_rf_folds)]
mae_lin_valid = mae_lin_folds[.!isnan.(mae_lin_folds)]

if length(r2_rf_valid) > 0
    mean_r2_rf  = mean(r2_rf_valid)
    std_r2_rf   = std(r2_rf_valid)
else
    mean_r2_rf  = NaN
    std_r2_rf   = NaN
end

if length(r2_lin_valid) > 0
    mean_r2_lin = mean(r2_lin_valid)
    std_r2_lin  = std(r2_lin_valid)
else
    mean_r2_lin = NaN
    std_r2_lin  = NaN
end

mean_mae_rf  = mean(mae_rf_valid)
std_mae_rf   = std(mae_rf_valid)
mean_mae_lin = mean(mae_lin_valid)
std_mae_lin  = std(mae_lin_valid)

println()
println("Random Forest:")
println("  R2  = $(round(mean_r2_rf, digits=4)) +/- $(round(std_r2_rf, digits=4))  ($(length(r2_rf_valid)) valid folds)")
println("  MAE = $(round(mean_mae_rf, digits=4)) +/- $(round(std_mae_rf, digits=4))")

println()
println("Linear Regression:")
println("  R2  = $(round(mean_r2_lin, digits=4)) +/- $(round(std_r2_lin, digits=4))  ($(length(r2_lin_valid)) valid folds)")
println("  MAE = $(round(mean_mae_lin, digits=4)) +/- $(round(std_mae_lin, digits=4))")

# ============================================================
# 16. PER-FOLD DETAILS
# ============================================================

println()
println("====================================================")
println("PER-FOLD DETAILS")
println("====================================================")

for (i, conc) in enumerate(unique_conc)
    println("Concentration $(conc) ppm: RF R2=$(round(r2_rf_folds[i], digits=4)) MAE=$(round(mae_rf_folds[i], digits=4)) | LIN R2=$(round(r2_lin_folds[i], digits=4)) MAE=$(round(mae_lin_folds[i], digits=4))")
end

# ============================================================
# 17. MODEL COMPARISON
# ============================================================

println()
println("====================================================")
println("MODEL COMPARISON")
println("====================================================")

println("Physics MAE = not available (C_est is computed locally and not stored in X_total)")
println("ML (RF) MAE  = $(round(mean_mae_rf, digits=4)) +/- $(round(std_mae_rf, digits=4))")
println("Linear MAE   = $(round(mean_mae_lin, digits=4)) +/- $(round(std_mae_lin, digits=4))")

println()
println("R2 RF  = $(round(mean_r2_rf, digits=4)) +/- $(round(std_r2_rf, digits=4))")
println("R2 LIN = $(round(mean_r2_lin, digits=4)) +/- $(round(std_r2_lin, digits=4))")

# ============================================================
# 18. VISUALIZATION
# ============================================================

# Collect all predictions across folds for scatter plot
all_y_true = Float64[]
all_y_pred_rf  = Float64[]
all_y_pred_lin = Float64[]

for (i, conc) in enumerate(unique_conc)
    let
        mask_test  = group_id .== conc
        mask_train = .!mask_test

        X_train = X_total[mask_train, :]
        y_train = y_total[mask_train]
        X_test  = X_total[mask_test, :]
        y_test  = y_total[mask_test]

        # Re-train RF for this fold
        model_rf = RandomForestRegressor(n_trees=200, max_depth=6)
        DecisionTree.fit!(model_rf, X_train, y_train)
        y_pred_rf = DecisionTree.predict(model_rf, X_test)

        append!(all_y_true, y_test)
        append!(all_y_pred_rf, y_pred_rf)

        # Re-train LIN for this fold
        n_features = size(X_train, 2)
        df_train = DataFrame(float.(X_train), Symbol.(["x$j" for j in 1:n_features]))
        df_train.y = y_train

        df_test = DataFrame(float.(X_test), Symbol.(["x$j" for j in 1:n_features]))

        try
            formula = @formula(y ~ x1 + x2 + x3 + x4 + x5 + x6 + x7 + x8 + x9 + x10 + x11)
            lin_model = lm(formula, df_train)
            y_pred_lin = GLM.predict(lin_model, df_test)
            append!(all_y_pred_lin, y_pred_lin)
        catch
            append!(all_y_pred_lin, fill(NaN, length(y_test)))
        end
    end
end

p5 = scatter(all_y_true, all_y_pred_rf,
    xlabel    = "True ppm",
    ylabel    = "Predicted ppm",
    title     = "LOCO Model Comparison",
    label     = "Random Forest",
    markersize = 5)

valid_lin = .!isnan.(all_y_pred_lin)
if sum(valid_lin) > 0
    scatter!(p5, all_y_true[valid_lin], all_y_pred_lin[valid_lin],
        label      = "Linear Regression",
        markersize = 5)
end

min_val = minimum(all_y_true)
max_val = maximum(all_y_true)
plot!(p5, [min_val, max_val], [min_val, max_val],
    label      = "Ideal",
    linewidth  = 2)

display(p5)
savefig(p5, joinpath(plots_dir, "LOCO_Model_Comparison.png"))


# ============================================================
# 19. FINAL MESSAGE
# ============================================================

println()
println("====================================================")
println("FINAL INTERPRETATION")
println("====================================================")

println("ML learns correction of physics-based Langmuir inversion")
println("Physics provides initial estimate (C_est)")
println("Random Forest corrects nonlinear bias and noise")
println("Evaluation method: LOCO (Leave-One-Concentration-Out)")
println("Each fold trains on all concentrations except one, tests on the left-out concentration")

# ============================================================
# 20. RANDOM 80/20 SPLIT (for R² evaluation)
# ============================================================

println()
println("====================================================")
println("RANDOM 80/20 SPLIT")
println("====================================================")

Random.seed!(1234)

n = size(X_total,1)


 perm = randperm(n)

 ntrain = Int(floor(0.8*n))

 train_idx = perm[1:ntrain]
 test_idx  = perm[ntrain+1:end]

 X_train = X_total[train_idx,:]
 y_train = y_total[train_idx]

 X_test = X_total[test_idx,:]
 y_test = y_total[test_idx]


model_rf = RandomForestRegressor(
    n_trees=200,
    max_depth=3
)

DecisionTree.fit!(model_rf, X_train, y_train)

y_pred_rf = DecisionTree.predict(model_rf, X_test)

ss_res = sum((y_test .- y_pred_rf).^2)
ss_tot = sum((y_test .- mean(y_test)).^2)

R2_rf = 1 - ss_res/ss_tot

println("Random Forest R² (80/20) = ", round(R2_rf,digits=4))

n_features = size(X_train,2)

df_train = DataFrame(float.(X_train),
                     Symbol.(["x$i" for i=1:n_features]))
df_train.y = y_train

df_test = DataFrame(float.(X_test),
                    Symbol.(["x$i" for i=1:n_features]))

formula = @formula(y ~ x1 + x2 + x3 + x4 + x5 + x6 + x7 + x8 + x9 + x10 + x11)

lin_model = lm(formula, df_train)

y_pred_lin = GLM.predict(lin_model, df_test)

ss_res = sum((y_test .- y_pred_lin).^2)
ss_tot = sum((y_test .- mean(y_test)).^2)

R2_lin = 1 - ss_res/ss_tot

println("Linear Regression R² (80/20) = ", round(R2_lin,digits=4))

# ============================================================
# 21. REPEATED RANDOM 80/20 SPLIT (R²)
# ============================================================

println()
println("====================================================")
println("REPEATED RANDOM 80/20 SPLIT")
println("====================================================")

Random.seed!(1234)

n_repeat = 100

r2_rf_all = Float64[]
r2_lin_all = Float64[]

for rep in 1:n_repeat

    perm = randperm(size(X_total,1))

    ntrain = Int(floor(0.8*length(perm)))

    train_idx = perm[1:ntrain]
    test_idx  = perm[ntrain+1:end]

    X_train = X_total[train_idx,:]
    y_train = y_total[train_idx]

    X_test = X_total[test_idx,:]
    y_test = y_total[test_idx]



    # -----------------------------
    # Random Forest
    # -----------------------------

    model_rf = RandomForestRegressor(
        n_trees=200,
        max_depth=6
    )

    DecisionTree.fit!(model_rf, X_train, y_train)

    y_pred_rf = DecisionTree.predict(model_rf, X_test)

    ss_res = sum((y_test .- y_pred_rf).^2)
    ss_tot = sum((y_test .- mean(y_test)).^2)

    if ss_tot > 0
        push!(r2_rf_all, 1 - ss_res/ss_tot)
    end

    # -----------------------------
    # Linear Regression
    # -----------------------------

    n_features = size(X_train,2)

    df_train = DataFrame(float.(X_train),
                         Symbol.(["x$i" for i in 1:n_features]))
    df_train.y = y_train

    df_test = DataFrame(float.(X_test),
                        Symbol.(["x$i" for i in 1:n_features]))

    formula = @formula(y ~ x1 + x2 + x3 + x4 + x5 + x6 + x7 + x8 + x9 + x10 + x11)

    try
        lin_model = lm(formula, df_train)

        y_pred_lin = GLM.predict(lin_model, df_test)

        ss_res = sum((y_test .- y_pred_lin).^2)
        ss_tot = sum((y_test .- mean(y_test)).^2)

        if ss_tot > 0
            push!(r2_lin_all, 1 - ss_res/ss_tot)
        end

    catch
        # skip this repetition if regression fails
    end

end

println()
println("Random Forest")
println("R² = $(round(mean(r2_rf_all),digits=4)) ± $(round(std(r2_rf_all),digits=4))")

println()

println("Linear Regression")
println("R² = $(round(mean(r2_lin_all),digits=4)) ± $(round(std(r2_lin_all),digits=4))")

# ============================================================
# 22. EXPORT RESULTS TO EXCEL
# ============================================================

println()
println("====================================================")
println("SAVING RESULTS TO EXCEL")
println("====================================================")

# 1. Extracted device parameters per file
df_parameters = DataFrame(
    File        = sample_id,
    Target_ppm  = y_total,
    I_on_A      = X_total[:, 1],
    I_off_A     = X_total[:, 2],
    Vth_V       = X_total[:, 3],
    K_fit       = X_total[:, 4],
    I_max_fit_A = X_total[:, 5],
    P_pos       = X_total[:, 6],
    P_neg       = X_total[:, 7],
    SS_V_dec    = X_total[:, 8],
    Mobility    = X_total[:, 9],
    Is_Negative = X_total[:, 10],
    C_mean_est  = X_total[:, 11]
)

# 2. Per-fold LOCO results
df_loco_folds = DataFrame(
    Test_ppm   = unique_conc,
    RF_R2      = r2_rf_folds,
    RF_MAE     = mae_rf_folds,
    Linear_R2  = r2_lin_folds,
    Linear_MAE = mae_lin_folds
)

# 3. Overall summary table (LOCO + Random Split)
df_summary = DataFrame(
    Method = [
        "LOCO - Random Forest",
        "LOCO - Linear Regression",
        "Random 80/20 (100 rep) - Random Forest",
        "Random 80/20 (100 rep) - Linear Regression"
    ],
    Mean_R2  = [mean_r2_rf, mean_r2_lin, mean(r2_rf_all), mean(r2_lin_all)],
    Std_R2   = [std_r2_rf,  std_r2_lin,  std(r2_rf_all),  std(r2_lin_all)],
    Mean_MAE = [mean_mae_rf, mean_mae_lin, NaN, NaN],
    Std_MAE  = [std_mae_rf,  std_mae_lin,  NaN, NaN]
)

# Save to a single Excel file with 3 sheets
excel_path = joinpath(folder_path, "results_output.xlsx")

XLSX.writetable(
    excel_path,
    overwrite = true,
    "Sensor_Parameters" => df_parameters,
    "LOCO_Details"      => df_loco_folds,
    "Model_Comparison"  => df_summary
)

println("Excel file successfully saved at: ", excel_path)

