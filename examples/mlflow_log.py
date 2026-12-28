"""Optional local tracking of actual synthetic benchmark results."""
import json,mlflow
r=json.load(open("benchmarks/results.json"))
mlflow.set_experiment("AISX VisionIQ synthetic baseline")
with mlflow.start_run():
    mlflow.log_params({"train_seed":r["train_seed"],"test_seed":r["test_seed"],"model_sha256":r["model_sha256"]})
    mlflow.log_metrics({"accuracy":r["classification"]["accuracy"],"precision":r["detection"]["precision"],"recall":r["detection"]["recall"],"p95_ms":r["latency_ms"]["p95"]})
    mlflow.log_artifact("models/shape-v1.json");mlflow.log_artifact("benchmarks/results.json")
