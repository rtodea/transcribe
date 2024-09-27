import os


def path_from_here(path):
    fragments = path.split("/")
    fragments.insert(0, os.path.dirname(__file__))
    return str(os.path.join(*fragments))
