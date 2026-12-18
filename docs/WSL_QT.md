# Qt on WSL

Use Ubuntu-24.04 with WSLg. This launcher uses installed packages in a prepared
Linux environment, independently of dirty source checkouts.

ANYfem requires Python 3.14 or newer, and the launcher refuses an older
environment. Environments prepared earlier (`reports/qt/linux-env`,
`reports/qt/integration-pr10/linux-env`) used an older Python: prepare a new
3.14 environment and name its interpreter in `ANYFEM_LINUX_PYTHON`. In the
commands below, replace `/path/to/env314` with that environment.

From PowerShell, start the workbench:

```powershell
wsl -d Ubuntu-24.04 -- env ANYFEM_LINUX_PYTHON=/path/to/env314/bin/python bash /mnt/c/Github/ANYfem/tools/run_qt_wsl.sh launch
```

Check OpenGL startup, viewport capture and shutdown:

```powershell
wsl -d Ubuntu-24.04 -- env ANYFEM_LINUX_PYTHON=/path/to/env314/bin/python bash /mnt/c/Github/ANYfem/tools/run_qt_wsl.sh smoke gpu
```

Check the independent Qt software viewer:

```powershell
wsl -d Ubuntu-24.04 -- env ANYFEM_LINUX_PYTHON=/path/to/env314/bin/python bash /mnt/c/Github/ANYfem/tools/run_qt_wsl.sh smoke software
```

Each run writes package versions/origins, effective Qt platform, backend diagnostics
and `glxinfo -B` output to a new `reports/qt/wsl` directory. Smoke runs also retain
a viewport PNG and report shutdown. `gpu` means the OpenGL viewer path; inspect
the recorded renderer to distinguish hardware acceleration from Mesa llvmpipe.
These checks establish WSL startup, not physical Linux GPU acceptance or scientific
qualification. ANYmesher 0.5.1 requires ANYgeometry[planar] >=0.4.7,<0.5. Use the
coordinated mesher/solver/viewer inputs in the README when preparing an environment;
an older existing environment is not upgraded by starting this launcher.
