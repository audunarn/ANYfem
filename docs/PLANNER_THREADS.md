# Planner threads

Structural preparation plans every plate and beam connection before meshing. Large models with pipes can plan for minutes.

| `ANYFEM_THREAD_ROUTE` | What happens |
|---|---|
| not set, or `late` | The ordinary planner starts at once. If it is still planning after `ANYFEM_THREAD_LATE_START` seconds (10), a planner with threads starts beside it. The first plan is used, the other planner is stopped (exactly: a threaded plan that is ready when the ordinary planner next checks for cancellation, a few thousand times a second, replaces it). |
| `1` | The planner with threads runs from the start, for models with at least 40 faces. |
| `0` | The ordinary planner alone. |

The planner with threads needs the free-threaded Python: `runtime-314t` beside the application, or the folder named by
`ANYGEOMETRY_THREAD_RUNTIME`. Without it, outside Windows, or with fewer than 8 logical processors the ordinary planner runs
alone. `ANYFEM_THREAD_COUNT` sets the number of threads (late start: a quarter of the processors, at most 4).

The result does not depend on which planner wins: this process checks the other planner's plan against its own model and
applies it itself. Only a plan counts; a refusal or failure of the second planner is left to the ordinary one.

**Why a delay and not a model size:** starting the second planner and checking its plan costs several seconds, and face counts
do not tell which models gain. Measured with 4 threads from the start: 41 plates and 4 columns as a stack of decks 51 to 34-38 s,
the same counts as a grid with columns inside its cells 12 to 15-17 s.

**Cost:** every call that could use the second planner first writes the model once (3 to 80 ms in models of up to 111 faces, 0.1 s for the
tripod). While both planners run: up to 4 more processor cores and a second process (about 800 MB for the 453-face tripod), and the threads of this process take turns every
0.2 ms instead of 5 ms (`sys.setswitchinterval`), so that starting the second planner is not held up; restored afterwards.
