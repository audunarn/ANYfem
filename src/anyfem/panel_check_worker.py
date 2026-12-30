"""Where the process of a panel check starts.  It must answer its parent within seconds, so that the solver is loaded only after that."""


def check_panels_of_result(**given):
    from .application.panel_check import calculate
    return calculate(**given)
