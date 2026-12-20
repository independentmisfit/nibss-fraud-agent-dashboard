"""check_tools.py: run the three agent tools directly, without Gemini.

Run this before deploying. You should see real fraud probabilities, and a higher
average on the fraud rows than on the normal rows. If a tool fails, this shows the
error here instead of hiding it inside the agent.

Run:  python check_tools.py
"""
import agent

fraud_ids = agent.df[agent.df["is_fraud"] == 1]["transaction_id"].tolist()
legit_ids = agent.df[agent.df["is_fraud"] == 0]["transaction_id"].tolist()

print("Model input columns:", len(agent.FEATURES))
print("\nOne fraud transaction:", fraud_ids[0])
print(agent.get_fraud_score(fraud_ids[0]))
print(agent.get_account_history(fraud_ids[0]))
print(agent.check_transaction_velocity(fraud_ids[0]))


def average_probability(ids):
    return sum(agent.get_fraud_score(t)["fraud_probability"] for t in ids) / len(ids)


print("\nAverage fraud probability on fraud rows: ", round(average_probability(fraud_ids), 3))
print("Average fraud probability on normal rows:", round(average_probability(legit_ids), 3))
