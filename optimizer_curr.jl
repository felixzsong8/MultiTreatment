using CSV, DataFrames, Random, StatsBase, Plots, StatsPlots

# ------------------------------
# Helper: Train and evaluate one dataset
# ------------------------------
function train_and_evaluate_policy(csv_file::String, label::String)
    println("\n==============================")
    println("Processing dataset: $label")
    println("==============================")

    # 1️⃣ Load data
    df = CSV.read(csv_file, DataFrame)

    # Define features and targets
    X = select(df, Not(r"^(treatment|o_mortality|rec_score|bucket|weight|propensity_|reward_)"))
    treatments = Vector(df[:, :treatment])
    outcomes   = convert(Vector{Bool}, df.o_mortality)
    weights    = df.weight

    @show size(treatments)
    @show unique(treatments)

    # 2️⃣ Reward estimator
    reward_est = IAI.CategoricalClassificationRewardEstimator(
        propensity_estimator = IAI.RandomForestClassifier(
            num_trees = 500,
            max_depth = 10,
            minbucket = 10,
            normalize_X = true,
            show_progress = false,
            missingdatamode = "separate_class",
        ),
        outcome_estimator = IAI.RandomForestClassifier(
            num_trees = 500,
            max_depth = 10,
            minbucket = 10,
            normalize_X = true,
            show_progress = false,
            missingdatamode = "separate_class",
        ),
        reward_estimator = :direct_method,
        propensity_min_value = 0.05,
        random_seed = 123,
    )
    # 3️⃣ Fit reward estimator
    train_predictions, reward_score = IAI.fit_predict!(
        reward_est,
        X, treatments, outcomes;
        sample_weight = weights,
        propensity_score_criterion = "misclassification",
        outcome_score_criterion = "misclassification",
    )

    rewards = train_predictions[:reward]
    describe(rewards)

    # 4️⃣ Train Optimal Policy Tree
    grid = IAI.GridSearch(
        IAI.OptimalTreePolicyMaximizer(
            random_seed = 123,
            max_categoric_levels_before_warning = 20,
            missingdatamode = "separate_class",
        ),
        max_depth = [6, 8],
        minbucket = [3, 5],
        cp = [0.0001, 0.0005, 0.001]
    )

    IAI.fit!(grid, X, rewards)
    best_model = IAI.get_learner(grid)

    println("✅ Policy optimization complete for $label.")

    # 5️⃣ Print decision rules
    function print_policy_rules(model; node=1, prefix="")
        if IAI.is_leaf(model, node)
            reward_row = IAI.get_policy_treatment_outcome(model, node)
            treat_names = names(parent(reward_row))
            reward_vals = [reward_row[t] for t in treat_names]
            best_idx  = argmax(reward_vals)
            best_treat = treat_names[best_idx]
            best_val  = reward_vals[best_idx]

            println(prefix * "→ Recommend treatment: $best_treat (reward = $(round(best_val, digits=4)))")
            for (t, r) in zip(treat_names, reward_vals)
                println(prefix * "   [$t : $(round(r, digits=4))]")
            end
        else
            feat   = IAI.get_split_feature(model, node)
            thresh = IAI.get_split_threshold(model, node)
            println(prefix * "IF $feat ≤ $(round(thresh, digits=4))")
            print_policy_rules(model; node=IAI.get_lower_child(model, node), prefix=prefix*"  ")
            println(prefix * "ELSE ( $feat > $(round(thresh, digits=4)) )")
            print_policy_rules(model; node=IAI.get_upper_child(model, node), prefix=prefix*"  ")
        end
    end

    println("\n🧩 Policy Decision Rules for $label:\n")
    print_policy_rules(best_model)

    # 6️⃣ Compute predicted policy value
    policy_preds = String.(IAI.predict(best_model, X))
    treatments_str = String.(treatments)
    reward_preds = train_predictions[:reward]

    # Safe reward lookup (handle missing treatment columns)
    all_treat_cols = names(reward_preds)
    policy_rewards = Float64[]
    for i in 1:nrow(X)
        tname = Symbol(policy_preds[i])
        if tname in all_treat_cols
            push!(policy_rewards, reward_preds[i, tname])
        else
            # fallback: if missing (e.g., "c" absent), use row mean reward
            push!(policy_rewards, mean(skipmissing(values(reward_preds[i, :]))))
        end
    end

    policy_value_pred = sum(weights .* policy_rewards) / sum(weights)

    @show size(policy_preds)
    @show unique(policy_preds)

    # 7️⃣ Observed policy value
    obs_value = sum(weights .* outcomes .* (treatments_str .== policy_preds)) / sum(weights)

    # 8️⃣ Summary
    println("\nTreatment distribution under learned policy:")
    println(countmap(policy_preds))

    return (label=label, predicted_value=policy_value_pred, observed_value=obs_value)
end


# ------------------------------
# Process all datasets
# ------------------------------
datasets = [
    ("GIST_processed_m.csv", "Unweighted"),
    ("GIST_processed_m_inv.csv", "Inverse Proportionality"),
    ("GIST_processed_m_minus.csv", "(1−p) Overlap"),
    ("GIST_processed_m_pure.csv", "Pure Overlap"),
]

results = [train_and_evaluate_policy(file, label) for (file, label) in datasets]

# ------------------------------
# Display comparison table
# ------------------------------
results_df = DataFrame(results)
println("\n📊 Policy Comparison Summary:")
println(results_df)

