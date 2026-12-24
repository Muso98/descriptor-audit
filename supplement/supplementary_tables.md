S1
| Lesion | Descriptor | Lesions with it | CBM | Proto-CBM, initial | Proto-CBM, guided |
|---|---|---|---|---|---|
| Mass | Irregular shape | 122 | 0.882 | 0.867 | 0.875 |
| Mass | Round/oval shape | 133 | 0.765 | 0.756 | 0.748 |
| Mass | Lobulated shape | 82 | 0.743 | 0.732 | 0.723 |
| Mass | Architectural distortion | 30 | 0.894 | 0.840 | 0.855 |
| Mass | Spiculated margin | 89 | 0.920 | 0.924 | 0.930 |
| Mass | Ill-defined margin | 114 | 0.706 | 0.624 | 0.674 |
| Mass | Circumscribed margin | 103 | 0.855 | 0.849 | 0.843 |
| Mass | Microlobulated margin | 27 | 0.751 | 0.650 | 0.705 |
| Mass | Obscured margin | 65 | 0.757 | 0.688 | 0.670 |
| Mass | Macro mean |  | 0.808 | 0.770 | 0.780 |
| Calcification | Pleomorphic | 173 | 0.733 | 0.726 | 0.725 |
| Calcification | Fine linear branching | 28 | 0.862 | 0.853 | 0.874 |
| Calcification | Amorphous | 54 | 0.776 | 0.768 | 0.794 |
| Calcification | Punctate | 41 | 0.707 | 0.580 | 0.641 |
| Calcification | Typically benign | 56 | 0.976 | 0.980 | 0.981 |
| Calcification | Clustered | 199 | 0.883 | 0.883 | 0.877 |
| Calcification | Linear/segmental | 62 | 0.869 | 0.857 | 0.874 |
| Calcification | Regional/diffuse | 6 | 0.868 | 0.850 | 0.884 |
| Calcification | Macro mean |  | 0.834 | 0.812 | 0.831 |

S2
| Descriptor | Lesions with it | CBM | Proto-CBM, initial | Guided, early push | Guided, late push |
|---|---|---|---|---|---|
| Irregular shape | 140 | 0.878 | 0.789 | 0.752 | 0.882 |
| Not circumscribed margin | 137 | 0.852 | 0.772 | 0.752 | 0.837 |
| Spiculated margin | 33 | 0.824 | 0.587 | 0.700 | 0.828 |
| Angular margin | 42 | 0.828 | 0.629 | 0.656 | 0.797 |
| Indistinct margin | 115 | 0.820 | 0.708 | 0.686 | 0.800 |
| Microlobulated margin | 36 | 0.750 | 0.661 | 0.645 | 0.763 |
| Hypoechoic | 148 | 0.726 | 0.491 | 0.594 | 0.697 |
| Posterior shadowing | 50 | 0.810 | 0.501 | 0.552 | 0.770 |
| Posterior enhancement | 36 | 0.792 | 0.536 | 0.512 | 0.711 |
| Halo | 55 | 0.795 | 0.692 | 0.690 | 0.814 |
| Calcification | 25 | 0.648 | 0.631 | 0.454 | 0.602 |
| Macro mean |  | 0.793 | 0.636 | 0.636 | 0.773 |

S3
| Descriptor | Lesions with it | CBM |
|---|---|---|
| Edge not regular | 2115 | 0.887 |
| Edge irregular | 1098 | 0.920 |
| Boundary not clear | 2089 | 0.881 |
| Boundary somewhat unclear or worse | 1476 | 0.910 |
| Boundary unclear | 829 | 0.931 |
| Calcification, definite | 436 | 0.897 |
| Calcification, micro | 301 | 0.900 |
| Hypoechoic | 2773 | 0.791 |
| Anechoic | 322 | 0.962 |
| Complex cystic-solid | 317 | 0.910 |
| Heterogeneous | 376 | 0.771 |
| Macro mean |  | 0.887 |

S4
| Lesion | Model | Seed 0 | Seed 1 | Seed 2 | Ensemble |
|---|---|---|---|---|---|
| Mass | Black-box | 0.838 | 0.847 | 0.840 | 0.844 |
| Mass | CBM | 0.840 | 0.853 | 0.847 | 0.850 |
| Mass | Proto-CBM, guided | 0.846 | 0.853 | 0.833 | 0.848 |
| Mass | Proto-CBM, initial | 0.848 | 0.835 | 0.839 | 0.844 |
| Mass | Frozen + LR | 0.794 | 0.794 | 0.792 | 0.794 |
| Calcification | Black-box | 0.793 | 0.797 | 0.788 | 0.797 |
| Calcification | CBM | 0.813 | 0.790 | 0.803 | 0.805 |
| Calcification | Proto-CBM, guided | 0.803 | 0.801 | 0.797 | 0.806 |
| Calcification | Proto-CBM, initial | 0.802 | 0.786 | 0.774 | 0.795 |
| Calcification | Frozen + LR | 0.719 | 0.723 | 0.720 | 0.720 |

S5
| Handling of poor overlap | CBIS-DDSM, 17 concepts | Units kept | CBIS-DDSM, 6 good-overlap concepts | BrEaST, 11 concepts | Units kept |
|---|---|---|---|---|---|
| Clip at 0.05 (main) | +0.88 | 100% | +0.94 | +0.24 | 100% |
| Clip at 0.01 | +0.70 | 100% | +0.94 | +0.24 | 100% |
| Trim to [0.05, 0.95] | +0.87 | 69% | +0.77 | +0.49 | 63% |
| Trim to [0.10, 0.90] | +0.87 | 54% | +0.77 | +0.18 | 48% |
| Overlap (ATO) weights | +0.90 | 100% | +0.89 | −0.01 | 100% |

S6
| Lesion | Descriptor | CBM reliance, AIPW (SD, 95% CI) | CBM intervention (SD) | Diagnostic weight |
|---|---|---|---|---|
| Mass | Irregular shape | +0.31 (+0.17, +0.46) | +0.63 | +0.11 |
| Mass | Round/oval shape | −0.22 (−0.33, −0.11) | +0.08 | −0.05 |
| Mass | Lobulated shape | −0.02 (−0.14, +0.09) | +0.34 | +0.04 |
| Mass | Architectural distortion | +0.77 (+0.61, +0.94) | +0.13 | +0.01 |
| Mass | Spiculated margin | +1.11 (+0.99, +1.23) | +1.80 | +0.50 |
| Mass | Ill-defined margin | +0.10 (−0.05, +0.25) | +0.81 | +0.16 |
| Mass | Circumscribed margin | −0.88 (−1.01, −0.75) | −0.64 | −0.31 |
| Mass | Microlobulated margin | +0.22 (−0.04, +0.47) | +0.78 | +0.18 |
| Mass | Obscured margin | −0.36 (−0.50, −0.21) | −0.43 | −0.26 |
| Calcification | Pleomorphic | +0.56 (+0.40, +0.71) | +0.88 | +0.17 |
| Calcification | Fine linear branching | +0.46 (+0.30, +0.63) | +1.25 | +0.33 |
| Calcification | Amorphous | +0.10 (−0.06, +0.26) | +0.48 | −0.13 |
| Calcification | Punctate | −0.31 (−0.60, −0.02) | −0.11 | −0.18 |
| Calcification | Typically benign | −0.37 (−0.65, −0.09) | −1.35 | −0.29 |
| Calcification | Clustered | +0.27 (+0.12, +0.43) | +0.42 | +0.00 |
| Calcification | Linear/segmental | −0.04 (−0.14, +0.07) | +0.86 | +0.05 |
| Calcification | Regional/diffuse | −0.34 (−0.88, +0.20) | +0.70 | −0.04 |

S7
| Descriptor | Primary | Without TFUSL | Without marked images | Without size | ATO weights | Trim to [0.10, 0.90] |
|---|---|---|---|---|---|---|
| Edge not regular | +0.34 / +0.11 | +0.35 / +0.10 | +0.42 / +0.13 | +0.41 / +0.13 | +0.29 / +0.10 | +0.29 / +0.10 |
| Edge irregular | +0.61 / +0.12 | +0.66 / +0.07 | +0.58 / +0.12 | +0.72 / +0.14 | +0.43 / +0.15 | +0.43 / +0.13 |
| Boundary not clear | +0.37 / +0.22 | +0.36 / +0.11 | +0.40 / +0.25 | +0.46 / +0.25 | +0.30 / +0.19 | +0.28 / +0.16 |
| Boundary somewhat unclear or worse | +0.44 / +0.14 | +0.42 / +0.19 | +0.46 / +0.13 | +0.57 / +0.18 | +0.37 / +0.16 | +0.37 / +0.18 |
| Boundary unclear | +0.83 / +0.23 | +0.82 / +0.21 | +0.82 / +0.20 | +0.89 / +0.28 | +0.31 / +0.17 | +0.28 / +0.15 |
| Calcification, definite | +0.20 / −0.01 | +0.48 / +0.00 | +0.16 / −0.04 | +0.23 / +0.00 | +0.09 / +0.04 | +0.07 / +0.08 |
| Calcification, micro | +0.24 / +0.02 | +0.80 / +0.00 | +0.10 / −0.01 | +0.26 / +0.01 | +0.10 / +0.07 | +0.09 / +0.10 |
| Hypoechoic | +0.24 / +0.14 | +0.26 / +0.10 | +0.31 / +0.15 | +0.21 / +0.13 | +0.28 / +0.15 | +0.27 / +0.14 |
| Anechoic | −0.35 / −0.18 | −0.49 / −0.26 | −0.37 / −0.22 | −0.37 / −0.18 | −0.48 / −0.18 | −0.46 / −0.19 |
| Complex cystic-solid | −0.10 / −0.12 | −0.11 / −0.08 | −0.16 / −0.12 | −0.17 / −0.12 | −0.28 / −0.15 | −0.32 / −0.19 |
| Heterogeneous | +0.06 / −0.06 | +0.06 / −0.02 | +0.15 / −0.06 | +0.08 / −0.05 | +0.06 / −0.04 | +0.11 / −0.04 |
| Spearman ρ | +0.89 | +0.61 | +0.76 | +0.94 | +0.85 | +0.74 |
