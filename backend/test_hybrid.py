from backend.ai_engine import analyze_report

report = """
The electrician was working on a panel that was still live,
but the electrical source had not been isolated before
maintenance began.
"""


result = analyze_report(report)


print("\n==============================")
print("HYBRID SAFETY ANALYSIS")
print("==============================")

print("\nSIF Prediction:")
print(result["sif_prediction"])

print("\nOriginal ML Prediction:")
print(result["ml_prediction"])

print("\nLife-Saving Rule:")
print(result["life_saving_rule"])

print("\nHazards:")
for item in result["hazards"]:
    print("-", item)

print("\nMissing Controls:")
for item in result["missing_controls"]:
    print("-", item)

print("\nEvidence:")
for item in result["evidence"]:
    print("-", item)

print("\nExplanation:")
print(result["explanation"])

print("\nRecommended Action:")
print(result["recommended_action"])

print("\nLLM Available:")
print(result["llm_available"])

print("\nLLM Error:")
print(result["llm_error"])