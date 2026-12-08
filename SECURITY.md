# Security Policy

## Supported versions

This is research code released alongside a paper. Security fixes are evaluated for the default branch (`main`).

## Reporting a vulnerability

Do not open a public issue for a suspected vulnerability or for exposed credentials, restricted data, or sensitive configuration. Report it privately, either:

- through GitHub's [private vulnerability reporting](https://github.com/OSU-SAI-Lab/From-Bands-to-Depth/security/advisories/new), or
- by email to **Hari Subramoni <subramoni.1@osu.edu>**.

Include a short description, the affected commit, reproduction steps where it is safe to share them, the potential impact, and any suggested mitigation.

## Model weights and untrusted files

The scripts load PyTorch checkpoints with `torch.load`, which can execute arbitrary code when given a malicious file. Only load weights from trusted sources, such as the official [Hugging Face model page](https://huggingface.co/rcsatyaki/Swin-BathyUnet). Report any concern about published weights through the channels above.

## Maintainer response

Maintainers will acknowledge reports, assess their severity and scope, coordinate a fix, and decide whether an advisory, patch, or documentation update is needed. The project does not commit to a specific response time.

## Contributor security expectations

Contributors must not commit secrets, credentials, private certificates, proprietary data, restricted datasets, or malicious code. A contribution that adds a dependency, network access, or a new data source must name it in the pull request, along with any credentials or permissions it requires.
