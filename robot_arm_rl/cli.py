"""Package console-script entry points."""
from dashboard import main as dashboard_main
from evaluate import main as eval_main
from plot_results import main as plot_main
from train import main as train_main
from tune import main as tune_main

__all__ = ["train_main", "eval_main", "plot_main", "tune_main", "dashboard_main"]
