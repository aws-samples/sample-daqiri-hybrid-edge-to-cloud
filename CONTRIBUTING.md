# Contributing

Thank you for your interest in contributing. Bug reports, fixes and documentation improvements are welcome.

## Reporting bugs and feature requests

Use the issue tracker. Include the steps to reproduce, the version of the code, any modifications you made, and details about your environment.

## Pull requests

1. Work against the latest `main` branch and check open pull requests first.
2. Keep the change focused on one fix or feature.
3. Run the tests (`PYTHONPATH=.:pylibs python3.12 -m pytest -q`) and, for infrastructure changes, a `cdk synth` so cdk-nag runs.
4. Use clear commit messages.

## Code of conduct

This project has adopted the [Amazon Open Source Code of Conduct](https://aws.github.io/code-of-conduct). See [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md).

## Security issue notifications

If you discover a potential security issue, notify AWS Security through the [vulnerability reporting page](https://aws.amazon.com/security/vulnerability-reporting/). Do not create a public issue.

## Licensing

See the [LICENSE](LICENSE) file. Contributions are accepted under the same license.
