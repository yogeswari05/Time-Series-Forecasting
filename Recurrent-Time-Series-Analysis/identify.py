import numpy as np
import torch
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression

def identify_recurrence_rnn(model, X, y, degree=3):
    model.eval()
    with torch.no_grad():
        X_t = torch.tensor(X, dtype=torch.float32).unsqueeze(-1)
        preds = model(X_t).detach().numpy().flatten()

    poly = PolynomialFeatures(degree=degree)
    X_poly = poly.fit_transform(X)
    reg = LinearRegression().fit(X_poly, preds)

    terms = poly.get_feature_names_out([f"x_{i}" for i in range(X.shape[1])])

    print("\n=========== Analytical Recurrence (Polynomial Approximation) ===========")
    expr = "x_k ≈ "
    expr += " + ".join([f"{coef:.4f}*{term}" for coef, term in zip(reg.coef_, terms)])
    expr += f" + {reg.intercept_:.4f}"
    print(expr)
    print("=======================================================================\n")

    with open("recurrence_equation.txt", "w", encoding="utf-8") as f:
        f.write(expr)

    return reg, poly
