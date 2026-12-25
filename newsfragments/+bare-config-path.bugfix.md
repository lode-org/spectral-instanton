A config named without a folder, as in `spectral-instanton rate run.toml`, finds
a surface library that is given by its file name alone. The library was looked
up in the search path of the dynamic loader instead of beside the config.
