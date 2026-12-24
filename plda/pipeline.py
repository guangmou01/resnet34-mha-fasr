# PATH: plda/pipeline.py
# A wrapped PLDA scoring pipeline for backend LR-score calculation

# This pipeline includes transformation:
# Feature data -> dimensions reduction -> centering -> whitening -> length transformation -> two-covariance PLDA

import os
import h5py
import numpy as np

from .pca import PCA
from .lda import LDA
from .transformation import Whiten, RG, LN
from .two_cov_plda import TwoCovPLDA

class pipeline:

    def __init__(self):
        pass

    def train(self,
              train_set_path: str = "train_set.h5",
              label_key: str = "labels",
              feature_key: str = "embeddings",
              dimensions_reduction: str = "PCA+LDA",
              pca_dim: int = None,
              pca_var: float = None,
              pca_reg: float = 0.01,
              lda_dim: int = None,
              lda_shrinkage: float = 0.1,
              whiten_reg: float = 0.01,
              length_transformation: str = "RG",
              em_iter: int = 50,
              save_path: str = "pipeline.h5") -> None:
        """
        :param train_set_path: Path to the train set (should be a .h5 file).
        :param label_key: Dataset key for labels in the .h5 file.
        :param feature_key: Dataset key for training embeddings/features in the .h5 file.
        :param dimensions_reduction: Dimensionality reduction methods.
                                     "PCA+LDA": principal component analysis -> linear discriminant analysis
                                     "PCA": principal component analysis
                                     "LDA": linear discriminant analysis
        :param pca_dim: Fixed number of the output PCA dimension.
        :param pca_var: Retained explained variance ratio.
        :param pca_reg: Regularization coefficient in PCA training.
        :param lda_dim: Fixed number of the output LDA dimension.
        :param lda_shrinkage: Shrinkage coefficient in LDA training.
        :param whiten_reg: Regularization coefficient in Whiten training.
        :param length_transformation: Transformation method for vector length.
                                      "RG" - Radial Gaussianization
                                      "LN" - Length Normalization/Equalization
        :param em_iter: Number of EM iterations for TwoCovPLDA.
        :param save_path: Path for saving the trained pipeline model/parameters.

        :return: A .h5 file containing all trained pipeline parameters.
        """

        # 1. Load the training data
        print(f"Step 1: Loading training data from {train_set_path}.")

        with h5py.File(train_set_path, "r") as f:
            labels = f[label_key][:]
            features = f[feature_key][:]

        labels = np.asarray(labels).reshape(-1)
        features = np.asarray(features, dtype=np.float64)

        print("Number of sources:", len(np.unique(labels)))
        print("Number of samples:", features.shape[0])
        print("Number of feature dimensions:", features.shape[1])

        # 2. Training dimensions reduction
        print("Step 2: Training dimensionality-reduction transformation.")

        PCA_V = None
        PCA_dim = None
        PCA_retained_var = None
        LDA_V = None

        pca=PCA(reg=pca_reg)
        lda=LDA(shrinkage=lda_shrinkage)

        if dimensions_reduction == "PCA+LDA":
            PCA_V, PCA_dim, PCA_retained_var = pca.train(X=features, pca_dim=pca_dim, pca_var=pca_var)
            features_reduced = pca.apply(data=features, V=PCA_V)
            print(f"PCA output dimensions: {features_reduced.shape[1]}")
            print(f"PCA retained variance: {PCA_retained_var:.4f}")
            if PCA_dim < lda_dim:
                raise ValueError(f"PCA output dimension ({PCA_dim}) is smaller than the requested LDA dimension ({lda_dim}).")
            LDA_V = lda.train(y=labels, X=features_reduced, lda_dim=lda_dim)
            features_reduced = lda.apply(data=features_reduced, V=LDA_V)
            print(f"LDA output dimensions: {features_reduced.shape[1]}")

        elif dimensions_reduction == "PCA":
            PCA_V, PCA_dim, PCA_retained_var = pca.train(X=features, pca_dim=pca_dim, pca_var=pca_var)
            features_reduced = pca.apply(data=features, V=PCA_V)
            print(f"PCA output dimensions: {features_reduced.shape[1]}")
            print(f"PCA retained variance: {PCA_retained_var:.4f}")

        elif dimensions_reduction == "LDA":
            LDA_V = lda.train(y=labels, X=features, lda_dim=lda_dim)
            features_reduced = lda.apply(data=features, V=LDA_V)
            print(f"LDA output dimensions: {features_reduced.shape[1]}")

        else:
            raise ValueError(f"Unsupported dimensions_reduction type: {dimensions_reduction}.")

        # 3. Centering
        print("Step 3: Centering.")

        Center_mean = np.mean(features_reduced, axis=0)
        features_centered = features_reduced - Center_mean

        # 4. Whitening
        print("Step 4: Whitening.")

        whitener = Whiten(reg=whiten_reg)
        Whiten_W = whitener.train(X=features_centered)
        features_whiten = whitener.apply(data=features_centered, W=Whiten_W)

        # 5. Length transformation
        print("Step 5: Length transformation.")

        if length_transformation == "RG":
            rg = RG()
            rg_model = rg.train(X=features_whiten)
            features_transformed = rg.apply(data=features_whiten, model=rg_model)

        elif length_transformation == "LN":
            features_transformed = LN(X=features_whiten)

        else:
            raise ValueError(f"Unsupported length_transformation type: {length_transformation}.")

        # 6. Train TwoCovPLDA
        print("Step 6: Training TwoCovPLDA.")

        plda = TwoCovPLDA()
        plda_model = plda.train(y=labels, X=features_transformed, n_iter=em_iter)


        # 7. Save model
        print(f"Step 7: Saving model to {save_path}.")

        save_dir = os.path.dirname(save_path)
        if save_dir:
            os.makedirs(save_dir, exist_ok=True)

        with h5py.File(save_path, "w") as f:

            # Dimensionality reduction
            if dimensions_reduction == "PCA+LDA":
                f.create_dataset("PCA_V", data=PCA_V)
                f.create_dataset("PCA_retained_var", data=PCA_retained_var)
                f.create_dataset("PCA_output_dim", data=PCA_dim)
                f.create_dataset("LDA_V", data=LDA_V)

            if dimensions_reduction == "PCA":
                f.create_dataset("PCA_V", data=PCA_V)
                f.create_dataset("PCA_retained_var", data=PCA_retained_var)
                f.create_dataset("PCA_output_dim", data=PCA_dim)

            if dimensions_reduction == "LDA":
                f.create_dataset("LDA_V", data=LDA_V)

            # Centering
            f.create_dataset("Center_mean", data=Center_mean)

            # Whitening
            f.create_dataset("Whiten_W", data=Whiten_W)

            # RG
            if length_transformation == "RG":
                f.create_dataset("RG_radius_sorted", data=rg_model["radius_sorted"])
                f.create_dataset("RG_target_radius", data=rg_model["target_radius"])
                f.create_dataset("RG_dim", data=rg_model["dim"])
                f.create_dataset("RG_eps", data=rg_model["eps"])

            # PLDA
            f.create_dataset("PLDA_mu", data=plda_model["mu"])
            f.create_dataset("PLDA_B_prec", data=plda_model["B_prec"])
            f.create_dataset("PLDA_W_prec", data=plda_model["W_prec"])
            f.create_dataset("PLDA_B_cov", data=plda_model["B_cov"])
            f.create_dataset("PLDA_W_cov", data=plda_model["W_cov"])
            f.create_dataset("PLDA_transform", data=plda_model["transform"])
            f.create_dataset("PLDA_psi", data=plda_model["psi"])
            f.create_dataset("PLDA_offset", data=plda_model["offset"])

            # Metadata
            f.create_dataset("N_sources", data=len(np.unique(labels)))
            f.create_dataset("N_samples", data=features.shape[0])
            f.create_dataset("Input_dim", data=features.shape[1])

            f.create_dataset("Dimension_reduction", data=np.bytes_(dimensions_reduction))
            f.create_dataset("PCA_var", data=np.nan if pca_var is None else pca_var)
            f.create_dataset("PCA_dim", data=np.nan if pca_dim is None else pca_dim)
            f.create_dataset("PCA_reg", data=pca_reg)
            f.create_dataset("LDA_dim", data=np.nan if lda_dim is None else lda_dim)
            f.create_dataset("LDA_shrinkage", data=lda_shrinkage)
            f.create_dataset("Whiten_reg", data=whiten_reg)

            f.create_dataset("Length_transformation", data=np.bytes_(length_transformation))
            f.create_dataset("EM_iter", data=em_iter)

        print("Model saved.")

    def scoring(self,
                x_q: np.ndarray,
                x_k: np.ndarray,
                model_path: str = "pipeline.h5") -> float:
        """
        Calculate common-source LR by a pre-trained pipeline model.

        :param x_q: Questioned-source vector with shape [1, n_features].
        :param x_k: Known-source vector with shape [1, n_features].
        :param model_path: The .h5 file returned by pipeline_pca.train().

        :return score: Uncalibrated natural-log-likelihood-ratio score, ln(LR).
        """

        x_q = np.asarray(x_q, dtype=np.float64)
        x_k = np.asarray(x_k, dtype=np.float64)

        with h5py.File(model_path, "r") as f:

            # Metadata
            length_transformation = f["Length_transformation"][()].decode("utf-8")

            # Dimensionality reduction
            pca_V = f["PCA_V"][:] if "PCA_V" in f else None
            lda_V = f["LDA_V"][:] if "LDA_V" in f else None

            # Centering
            Center_mean = f["Center_mean"][:]

            # Whitening
            Whiten_W = f["Whiten_W"][:]

            # RG
            if length_transformation == "RG":
                RG_model = {
                    "radius_sorted": f["RG_radius_sorted"][:],
                    "target_radius": f["RG_target_radius"][:],
                    "dim": f["RG_dim"][()],
                    "eps": f["RG_eps"][()]
                }

            # PLDA
            PLDA_model = {
                "transform": f["PLDA_transform"][:],
                "offset": f["PLDA_offset"][:],
                "psi": f["PLDA_psi"][:]
            }

        # 1. Dimensionality reduction
        if pca_V is not None:
            pca = PCA()
            x_q = pca.apply(data=x_q, V=pca_V)
            x_k = pca.apply(data=x_k, V=pca_V)

        if lda_V is not None:
            lda = LDA()
            x_q = lda.apply(data=x_q, V=lda_V)
            x_k = lda.apply(data=x_k, V=lda_V)

        # 2. Centering
        x_q = x_q - Center_mean
        x_k = x_k - Center_mean

        # 3. Whitening
        whitener = Whiten()
        x_q = whitener.apply(data=x_q, W=Whiten_W)
        x_k = whitener.apply(data=x_k, W=Whiten_W)

        # 4. Length transformation
        if length_transformation == "RG":
            rg = RG()
            x_q = rg.apply(data=x_q, model=RG_model)
            x_k = rg.apply(data=x_k, model=RG_model)

        elif length_transformation == "LN":
            x_q = LN(X=x_q)
            x_k = LN(X=x_k)

        else:
            raise ValueError(f"Unsupported length_transformation: {length_transformation}.")

        # 5. PLDA scoring
        plda = TwoCovPLDA()
        score = plda.scoring(x_q=x_q, x_k=x_k, model=PLDA_model)

        return score










