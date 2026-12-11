# Grounded or Not

A deterministic claim-level grounding checker that evaluates whether an AI assistant's answer is supported by a reference policy document, flags contradictions or unsupported claims, and optionally checks for missing required facts[cite: 1, 2].

## Setup

No paid APIs or external packages are required—it uses the Python standard library only.

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1