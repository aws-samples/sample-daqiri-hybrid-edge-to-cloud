# Security Assessment Report

Generated: 2026-11-05 10:11:40

## Executive Summary

- **Total Findings**: 311
  - Critical: 0
  - High: 5
  - Medium: 4
  - Low: 302

## Tools Used

### Security Scanning
- **ASH (Automated Security Helper)** (3): Static analysis, dependency checking, secrets detection, IaC scanning
- **CDK Nag**: AWS CDK security best-practice validation (when applicable)

### Threat-Model and DSR Documents
Threat-model and Data Security Requirements (DSR) documents are
produced by the security-assessment-agent (Phase 4) — see
`threat-model.{json,md}` and `dsr.{json,xlsx,md}` in the same S3
prefix as this report.

## Critical and High Severity Findings

### SECRETS: SECRET-BASE64-HIGH-ENTROPY-STRING: Secret of type 'Base64 High Entropy String' detected in file '/tmp/project-exec-20261

- **Severity**: HIGH
- **Description**: Secret of type 'Base64 High Entropy String' detected in file '/tmp/project-exec-20261105100917/infra/cdk.out/DaqiriPocStack.template.json' at line 401
- **Remediation**: No remediation provided
- **Source**: ash/secrets

### SECRETS: SECRET-BASE64-HIGH-ENTROPY-STRING: Secret of type 'Base64 High Entropy String' detected in file '/tmp/project-exec-20261

- **Severity**: HIGH
- **Description**: Secret of type 'Base64 High Entropy String' detected in file '/tmp/project-exec-20261105100917/infra/cdk.out/DaqiriPocStack.template.json' at line 451
- **Remediation**: No remediation provided
- **Source**: ash/secrets

### SECRETS: SECRET-BASE64-HIGH-ENTROPY-STRING: Secret of type 'Base64 High Entropy String' detected in file '/tmp/project-exec-20261

- **Severity**: HIGH
- **Description**: Secret of type 'Base64 High Entropy String' detected in file '/tmp/project-exec-20261105100917/infra/cdk.out/DaqiriPocStack.template.json' at line 879
- **Remediation**: No remediation provided
- **Source**: ash/secrets

### SECRETS: SECRET-BASE64-HIGH-ENTROPY-STRING: Secret of type 'Base64 High Entropy String' detected in file '/tmp/project-exec-20261

- **Severity**: HIGH
- **Description**: Secret of type 'Base64 High Entropy String' detected in file '/tmp/project-exec-20261105100917/infra/cdk.out/DaqiriPocStack.template.json' at line 1371
- **Remediation**: No remediation provided
- **Source**: ash/secrets

### SAST: trailofbits.python.pickles-in-pytorch.pickles-in-pytorch: Functions reliant on pickle can result in arbitrary code execu

- **Severity**: HIGH
- **Description**: Functions reliant on pickle can result in arbitrary code execution.  Consider loading from `state_dict`, using fickling, or switching to a safer serialization method like ONNX
- **Remediation**: No remediation provided
- **Source**: ash/unknown

## Recommendations

1. Address all critical and high severity findings immediately
2. Review the threat-model and DSR documents from the security-assessment-agent
3. Ensure compliance with required frameworks
4. Enable continuous security scanning with ASH
