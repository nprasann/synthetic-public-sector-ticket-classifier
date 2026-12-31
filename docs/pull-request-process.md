# Review and approval

Open changes as pull requests against main. Review the diff, run the Tests workflow and get an independent collaborator's approval before merging.

Repository administrators should configure an active branch ruleset targeting main:

- Require a pull request before merging.
- Require one approving review and dismiss stale approvals after new commits.
- Require review conversation resolution.
- Require the Tests workflow's unit-tests check after its first run registers that check.
- Block force pushes and deletion of main.

These settings need repository administrator access. The template and CI workflow do not enforce approval on their own. A pull request author cannot approve their own PR. Add an appropriate independent collaborator before requiring approval in a solo repository.

Do not put model weights or generated output directories in a PR. Synthetic comparison results can be summarized in the PR body.
