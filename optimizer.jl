using CSV, DataFrames, Random

# 1. Load matched dataset
df = CSV.read("GIST_processed_m.csv", DataFrame)

# Define features, treatment, and outcome
X = select(df, Not([:treatment, :o_mortality, :rec_score, :bucket, :weight]))
treatments = df.treatment
outcomes = convert(Vector{Bool}, df.o_mortality)  # true = died
weights = df.weight

#2. Create reward estimator (survival version)
reward_est = IAI.CategoricalClassificationRewardEstimator(
    propensity_estimator = IAI.RandomForestClassifier(
        show_progress = false,
        missingdatamode = "separate_class",
    ),
    outcome_estimator = IAI.RandomForestClassifier(
        show_progress = false,
        missingdatamode = "separate_class",
    ),
    reward_estimator = :direct_method,
    propensity_min_value = 0.1,
    random_seed = 123,
)

# 3. Fit reward estimator
train_predictions, reward_score = IAI.fit_predict!(
    reward_est,
    X, treatments, outcomes,
    sample_weight = weights,
    propensity_score_criterion = "misclassification",
    outcome_score_criterion = "misclassification",
)

rewards = train_predictions[:reward]

# 4. Train optimal policy tree
grid = IAI.GridSearch(
    IAI.OptimalTreePolicyMaximizer(
        random_seed = 123,
        max_categoric_levels_before_warning = 20,
        missingdatamode = "separate_class",
    ),
    max_depth = [3, 4, 5],
    minbucket = [5, 10, 15],
    cp = [0.001, 0.005],
)

IAI.fit!(grid, X, rewards)

best_model = IAI.get_learner(grid)
println("✅ Policy optimization complete.")

# 5. Print decision rules manually
function print_policy_rules(model; node=1, prefix="")
    if IAI.is_leaf(model, node)
        # Extract reward predictions for all treatments in this leaf
        reward_row = IAI.get_policy_treatment_outcome(model, node)
        treatments = names(parent(reward_row))  # column names of the parent DataFrame
        rewards = [reward_row[t] for t in treatments]  # extract values per treatment

        # Identify best treatment (maximum reward)
        best_idx = argmax(rewards)
        best_treat = treatments[best_idx]
        best_val = rewards[best_idx]

        # Print clean output
        println(prefix * "→ Recommend treatment: $best_treat (reward = $(round(best_val, digits=4)))")
        for (t, r) in zip(treatments, rewards)
            println(prefix * "   [$t : $(round(r, digits=4))]")
        end

    else
        feat = IAI.get_split_feature(model, node)
        thresh = IAI.get_split_threshold(model, node)
        println(prefix * "IF $feat ≤ $(round(thresh, digits=4))")
        print_policy_rules(model; node=IAI.get_lower_child(model, node), prefix=prefix*"  ")

        println(prefix * "ELSE ( $feat > $(round(thresh, digits=4)) )")
        print_policy_rules(model; node=IAI.get_upper_child(model, node), prefix=prefix*"  ")
    end
end

println("\n🧩 Policy Decision Rules:\n")
print_policy_rules(best_model)