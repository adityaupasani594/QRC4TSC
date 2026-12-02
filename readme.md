
# SARC

This repository contains an implementation of the paper:

> **Spectral-Aware Reservoir Computing for Fast and Accurate Time Series Classification**  


##  Dependencies


- `python==3.8`
- `torch==1.10.0`
- `numpy==1.24.4`
- `scikit-learn==1.3.2`
- `PyWavelets==1.4.1`
- `statsmodels==0.14.1`


## Dataset

We sincerely appreciate the contributors of the UCR Archive for providing the valuable datasets.

This implementation uses datasets from the [UCR Time Series Classification Archive](https://www.cs.ucr.edu/~eamonn/time_series_data_2018/).


##  Running

After preparing your dataset, run the classification using:

```bash
python run.py --d <dataset_name>
```


##  Citation


```bibtex
@inproceedings{sarc,
  title={Spectral-Aware Reservoir Computing for Fast and Accurate Time Series Classification},
  author={Liu, Shikang and Wei, Chuyang and Zhou, Xiren and Chen, Huanhuan},
  booktitle={International Conference on Machine Learning},
  year={2025},
  organization={PMLR}
}
```

## Acknowledgements

We appreciate the following GitHub repos a lot for their valuable code:

- [https://github.com/thuml/Time-Series-Library](https://github.com/thuml/Time-Series-Library)
- [https://github.com/sktime/sktime](https://github.com/sktime/sktime)
- [https://github.com/qianlima-lab/ConvMESN](https://github.com/qianlima-lab/ConvMESN)
- [https://github.com/angus924/hydra](https://github.com/angus924/hydra)


