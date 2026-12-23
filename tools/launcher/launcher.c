/* DitherPie.exe: starts the bundled Python on app\tools\launch.py.
   The folder holding this file becomes DITHER_PIE_HOME and the working directory. */
#include <windows.h>

static wchar_t home[32768], command[32768 * 3];

static void append(const wchar_t *text) {
    lstrcatW(command, text);
}

int WINAPI wWinMain(HINSTANCE instance, HINSTANCE previous, PWSTR arguments, int show) {
    STARTUPINFOW startup = {sizeof startup};
    PROCESS_INFORMATION process;
    wchar_t *slash;
    DWORD length = GetModuleFileNameW(NULL, home, 32767);
    (void)instance, (void)previous, (void)show;
    if (!length || length >= 32767 || !(slash = wcsrchr(home, L'\\')))
        return 1;
    *slash = 0;
    SetEnvironmentVariableW(L"DITHER_PIE_HOME", home);
    SetCurrentDirectoryW(home);
    append(L"\"");
    append(home);
    append(L"\\python\\pythonw.exe\" -X utf8 \"");
    append(home);
    append(L"\\app\\tools\\launch.py\" ");
    if (lstrlenW(arguments) < 32000)
        append(arguments);
    if (!CreateProcessW(NULL, command, NULL, NULL, FALSE, 0, NULL, home, &startup, &process)) {
        MessageBoxW(NULL, L"Could not start python\\pythonw.exe. Extract the whole DitherPie folder "
                    L"and keep DitherPie.exe beside the python and app folders.", L"Dither Pie", MB_ICONERROR);
        return 1;
    }
    CloseHandle(process.hThread);
    CloseHandle(process.hProcess);
    return 0;
}
