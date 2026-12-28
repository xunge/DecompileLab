"""Compatibility entry point for controllers started before the package migration."""
from runpy import run_module

if __name__ == '__main__':
    run_module('experiments.full_tuning.large_train', run_name='__main__')
