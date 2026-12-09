"""Monitoring module for flight delay severity prediction.

Exports:
- schema: Postgres tables (predictions, labels, prediction_vs_label view)
- subgroup_metrics: per-carrier / per-airport macro-F1 computation
- compute_rolling_f1: 24h/6h rolling macro-F1 for Prometheus
- quality_gate: automated promotion gate for staging
"""
