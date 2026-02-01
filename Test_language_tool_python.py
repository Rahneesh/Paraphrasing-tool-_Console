import language_tool_python

tool = language_tool_python.LanguageTool('en-US', remote_server=None)  # forces local
print(tool.check("She go to school yesterday."))