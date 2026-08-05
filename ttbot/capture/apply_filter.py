import os
import json

from ttbot.paths import FILTERS_JSON
from ttbot.capture import filters
from collections import Counter, defaultdict

class FilterApplier:
    def __init__(self, preset_name):
        self.filters = self.load_preset(preset_name)

    def load_presets(self):
        file_path = str(FILTERS_JSON)
        if os.path.exists(file_path):
            with open(file_path, 'r') as file:
                return json.load(file)
        else:
            raise FileNotFoundError("filters.json not found.")

    def load_preset(self, preset_name):
        presets = self.load_presets()
        if preset_name not in presets:
            raise ValueError(f"Preset '{preset_name}' not found.")

        preset_filters = []
        for filter_config in presets[preset_name]:
            filter_type = filter_config["type"]

            filter_obj = getattr(filters, filter_type)()
            filter_obj.config = filter_obj.deserialize_config(filter_config["config"])
            preset_filters.append(filter_obj)

        return preset_filters

    def apply(self, image):
        infos = {}
        filters_cnt = defaultdict(int)

        for filter_obj in self.filters:
            image, info = filter_obj.apply(image)
            # infos[HSVFilter.0] = info
            # .0 because there can be multiple filters of the same type
            key = f'{filter_obj.__class__.__name__}.{filters_cnt[filter_obj.__class__.__name__]}'
            infos[key] = info
            filters_cnt[filter_obj.__class__.__name__] += 1
            
        return image, infos
