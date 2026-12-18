# Data

The HOMO-MEX 2024 datasets are not licensed as part of this repository.

1. Register through the [official HOMO-MEX 2024 site](https://sites.google.com/view/homomex/home) and obtain the data from the organizers.
2. Accept and follow the organizers' terms and any platform or copyright restrictions.
3. For Track 1, place the authorized file at `data/track_1_dev.csv` with columns `content,label`.

Do not commit the source CSV files. This repository ignores `data/*.csv` because Track 1 contains full X/Twitter post text and Track 3 contains full song lyrics. Moving those files to another public host would not resolve the underlying redistribution restrictions.
