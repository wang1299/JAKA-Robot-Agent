"""Launch Transformers serve with an accurate catalog for a forced local model.

Transformers 5.17 lists the Hugging Face download cache at /v1/models, omitting
the local model supplied on its command line (and failing if that cache is
absent). This entry point reports the configured, preloaded local model without
changing weights, generation handlers, precision, or the installed package.
"""
from pathlib import Path


def install_local_catalog(manager_class):
    original = manager_class.get_gen_models

    def registered_models(self, cache_dir=None):
        model = getattr(self, 'force_model', None)
        if model and Path(model).is_absolute() and Path(model).is_dir():
            return [{'id': str(model), 'object': 'model', 'owned_by': 'local',
                     'created': int(Path(model).stat().st_mtime)}]
        return original(cache_dir)

    manager_class.get_gen_models = registered_models


def main():
    from transformers.cli.serving.model_manager import ModelManager
    install_local_catalog(ModelManager)
    from transformers.cli.transformers import main as transformers_main
    transformers_main()


if __name__ == '__main__':
    main()
