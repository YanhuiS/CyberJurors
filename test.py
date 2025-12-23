import json

config = {
    '0': 'gemini-2.5-flash-all',
    '1': 'gemini-2.5-flash-all',
    '2': 'gemini-2.5-flash-all',
    '3': 'gemini-2.5-flash-all',
    '4': 'gemini-2.5-flash-all',
    '5': 'gemini-2.5-flash-all',
    '6': 'gemini-2.5-flash-all',
    '7': 'gemini-2.5-flash-all',
    '8': 'gemini-2.5-flash-all',
    '9': 'gemini-2.5-flash-all',
    '10': 'gemini-2.5-flash-all', 
    '11': 'gemini-2.5-flash-all', 
    '12': 'gemini-2.5-flash-all', 
    '13': 'gemini-2.5-flash-all', 
    '14': 'gemini-2.5-flash-all', 
    '15': 'gemini-2.5-flash-all', 
    '16': 'gemini-2.5-flash-all', 
}

with open('scripts/config/comment_models.json', 'w', encoding='utf-8') as f:
    json.dump(config, f, indent=2)