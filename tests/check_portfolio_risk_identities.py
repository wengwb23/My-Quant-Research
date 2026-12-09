"""Known independent, identical and negatively correlated portfolios validate interpretation."""
import numpy as np
from research_portfolio_common_risk import risk_fields

def main():
    w=np.repeat(.2,5);ind=risk_fields(np.eye(5),w);same=risk_fields(np.ones((5,5)),w);negative=risk_fields(1.2*np.eye(5)-.2*np.ones((5,5)),w)
    assert np.isclose(ind['effective_cov_dimension'],5) and np.isclose(ind['cross_fraction'],0)
    assert np.isclose(same['effective_cov_dimension'],1) and np.isclose(same['cross_fraction'],.8)
    assert same['estimated_vol']>ind['estimated_vol']>negative['estimated_vol']
    assert np.isclose(negative['cross_fraction'],-4),'Cross term is not a probability'
    assert np.isclose(ind['max_risk_contribution'],.2)
    print('PASS: independent/identical/negative covariance identities and effective dimension')

if __name__=='__main__':main()
