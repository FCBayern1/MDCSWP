@echo off
echo ========================================
echo  Running Multi-Datacenter Test
echo ========================================

rem Compile the test
echo Compiling TestMultiDatacenter...
mvn compile

if %ERRORLEVEL% NEQ 0 (
    echo Compilation failed!
    pause
    exit /b 1
)

rem Run the test
echo.
echo Running TestMultiDatacenter...
mvn exec:java -Dexec.mainClass="test.TestMultiDatacenter" -Dexec.classpathScope="compile"

pause