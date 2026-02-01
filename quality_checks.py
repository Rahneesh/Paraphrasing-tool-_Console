import language_tool_python

# Initialize LanguageTool for US English
# remote_server=None forces local LanguageTool usage, This is used to avoid run time errors in the languagetool versions zip file
tool = language_tool_python.LanguageTool('en-US', remote_server=None)

def grammar_score(text):
    # Run grammar check on the input text
    matches = tool.check(text)

    errors=0
    # Total number of grammar/spelling issues found
    errors = len(matches)
    # Scoring logic -> Start from 100 and subtract 5 points per error
    score = max(0, 100 - errors * 5)

    details = []
    for m in matches:
        details.append({
            "message": m.message,              # Description of the issue
            "offset": m.offset,                # Position of error in text
            "length": m.error_length,          # Length of the erroneous text
            "replacements": m.replacements     # Suggested corrections
        }) 

    return score, details
    


