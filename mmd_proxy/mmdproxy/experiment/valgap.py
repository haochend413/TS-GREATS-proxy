"""Disabled compatibility shim for the former validation-to-test screen.

Ranking candidate validation blocks against test used the holdout to design the
experiment. The public CLI no longer exposes this stage; these functions remain
only to turn old imports into a clear refusal instead of silently opening test.
"""


_MESSAGE = (
    'valgap is disabled by the holdout policy: ranking candidate validation '
    'sets against test uses the holdout to design the experiment. Choose '
    'validation sets without test, then evaluate test once after validation '
    'selects the checkpoint.'
)


def measure(*_args, **_kwargs):
    raise SystemExit(_MESSAGE)


def run(*_args, **_kwargs):
    raise SystemExit(_MESSAGE)
