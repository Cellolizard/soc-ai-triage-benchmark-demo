# TypeSafe SOC triage demo

Standalone, synthetic, Google SecOps-shaped research harness for evaluating where structured decision models can improve security-operations workflows.

## Overview

- Mock mode is the default and must remain usable without provider credentials.
- Live TypeSafe/LLM calls require explicit configuration and must be visibly marked as live experiment runs.
- All data is synthetic and fictional.
- Response actions are simulated; no external containment, account, notification, ticketing, or other side effect is implicit.
- Model, SDK, workflow, SOP, scenario, and configuration versions must be recorded for reproducibility.

## Configuration

Use [`.env.example`](.env.example) as the environment-variable reference. 

`SOC_DEMO_MODE=mock` is the required safe default. Provider-specific credentials and model identifiers are optional and should be configured only for an explicitly selected experiment arm.
