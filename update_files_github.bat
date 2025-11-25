:: Download eDrives repository
git clone https://github.com/jdjotad/5AT020-eDrives temp

:: Copy the content of the repository to the current directory (rsync equivalent)
robocopy temp . /E /MOVE /XD .git /XF .gitignore

:: Force remove temp folder if it's still there (sometimes robocopy leaves it)
rmdir /s /q temp