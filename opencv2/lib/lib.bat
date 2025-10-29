@echo off
for %%I in (*.lib) do echo %%I>>all.txt
for %%I in (*8.2d.lib) do echo %%I>>adebug.txt
for %%I in (*8.2.lib) do echo %%I>>arelease.txt
pause
