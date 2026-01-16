from pprint import pprint, pformat

data = {
    'users': [
        {'id': 1, 'name': 'Alice',    'roles': ['admin','user']},
        {'id': 2, 'name': 'Bob',      'roles': ['user']},
        {'id': 3, 'name': 'Charlie',  'roles': ['guest','user']},
    ],
    'settings': {
        'theme': 'dark',
        'features': {
            'beta': True,
            'max_items': 200,
        }
    }
}


from pprint import PrettyPrinter

pp = PrettyPrinter(
    indent=4,        # number of spaces per level
    width=60,        # max characters per line
    depth=None,      # max nesting depth (None for no limit)
    sort_dicts=True  # sort dictionary keys alphabetically (Python 3.8+)
)

# Pretty-print to the console:
pp.pprint(data)

