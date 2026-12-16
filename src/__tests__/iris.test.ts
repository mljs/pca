// Ref: http://www.r-bloggers.com/computing-and-visualizing-pca-in-r/
import { toBeDeepCloseTo } from 'jest-matcher-deep-close-to';
import { getNumbers } from 'ml-dataset-iris';
import { Matrix } from 'ml-matrix';
import { expect, describe, it } from 'vitest';

import { PCA } from '../pca';

expect.extend({ toBeDeepCloseTo });
const iris = getNumbers();

const expectedLoadings = [
  [0.521, 0.269, 0.58, 0.565],
  [0.377, 0.923, 0.024, 0.067],
  [0.72, 0.244, 0.142, 0.634],
  [0.261, 0.124, 0.801, 0.524],
];

const expectedLoadingsNIPALS = [
  [0.5211, -0.2693, 0.5804, 0.5649],
  [0.3774, 0.9233, 0.0245, 0.067],
  [0.7196, -0.2444, -0.1421, -0.6343],
  [-0.2613, 0.1235, 0.8014, -0.5236],
];

const expectedLoadingsSquare = [
  [0.6637, 0.5054, 0.4075, 0.3712],
  [0.115, 0.4035, 0.7622, 0.4928],
  [0.4861, 0.7503, 0.2176, 0.3914],
  [0.5566, 0.136, 0.4533, 0.6827],
];

describe('iris dataset test method covarianceMatrix', () => {
  const pca = new PCA(iris, { scale: true, method: 'covarianceMatrix' });
  it('loadings', () => {
    const loadings = pca
      .getLoadings()
      .to2DArray()
      .map((x) => x.map((y) => Math.abs(y)));
    expect(loadings).toBeDeepCloseTo(expectedLoadings, 3);
  });
});

describe('iris dataset test wrong method', () => {
  it('wrong method', () => {
    // @ts-expect-error We test an error
    expect(() => new PCA(iris, { scale: true, method: 'variance' })).toThrow(
      'unknown method: variance',
    );
  });
});

describe('iris dataset', () => {
  const pca = new PCA(iris, { scale: true, method: 'SVD' });
  it('loadings', () => {
    const loadings = pca
      .getLoadings()
      .to2DArray()
      .map((x) => x.map((y) => Math.abs(y)));
    expect(loadings).toBeDeepCloseTo(expectedLoadings, 3);
  });
  it('standard deviation', () => {
    expect(pca.getStandardDeviations()).toBeDeepCloseTo(
      [1.7084, 0.956, 0.3831, 0.1439],
      4,
    );
  });
  it('explained variance', () => {
    expect(pca.getExplainedVariance()).toBeDeepCloseTo(
      [0.7296, 0.2285, 0.03669, 0.00518],
      4,
    );
  });
  it('cumulative variance', () => {
    expect(pca.getCumulativeVariance()).toBeDeepCloseTo(
      [0.7296, 0.9581, 0.9948, 1],
      4,
    );
  });
  it('prediction', () => {
    const pred = pca.predict(iris.slice(0, 2));
    expect(pred.to2DArray()).toBeDeepCloseTo(
      [
        [-2.257, -0.478, 0.127, -0.024],
        [-2.074, 0.672, 0.234, -0.103],
      ],
      3,
    );
  });
  it('inverting scaled', () => {
    const input = iris.slice(0, 2);
    const pred = pca.predict(input);

    const inv = pca.invert(pred);

    expect(inv.to2DArray()).toBeDeepCloseTo(input);
  });
  it('restores excluded constant features when inverting scaled data', () => {
    const dataset = iris.map((row) => [1, ...row, 2, 3]);
    const model = new PCA(dataset, { scale: true, ignoreZeroVariance: true });
    const serialized = JSON.stringify(model.toJSON());
    const loaded = PCA.load(JSON.parse(serialized));
    const input = dataset.slice(0, 5);

    for (const fitted of [model, loaded]) {
      const scores = fitted.predict(input);
      expect(scores.columns).toBe(4);
      expect(fitted.invert(scores).to2DArray()).toBeDeepCloseTo(input);
      expect(fitted.predict(input).to2DArray()).toEqual(scores.to2DArray());
    }
  });

  it('inverting not scaled', () => {
    const dataset = [
      [1, 2, 3],
      [0, 3, 5],
      [2, 2, 2],
    ];
    const newpca = new PCA(dataset);
    const pred = newpca.predict(dataset);

    const inv = newpca.invert(pred);

    expect(inv.to2DArray()).toBeDeepCloseTo(dataset);
  });
});

describe('iris dataset with provided covariance matrix', () => {
  const dataset = new Matrix(iris);
  const mean = dataset.mean('column');
  const stdevs = dataset.standardDeviation('column', { mean });
  dataset.subRowVector(mean).divRowVector(stdevs);
  const covarianceMatrix = dataset
    .transpose()
    .mmul(dataset)
    .div(dataset.rows - 1);
  const pca = new PCA(covarianceMatrix, { isCovarianceMatrix: true });
  it('loadings', () => {
    const loadings = pca
      .getLoadings()
      .to2DArray()
      .map((x) => x.map((y) => Math.abs(y)));
    expect(loadings).toBeDeepCloseTo(expectedLoadings, 3);
  });
});

describe('iris dataset with computed covariance matrix', () => {
  const subData = iris.slice(0, 4);
  const pca = new PCA(subData, {
    scale: true,
    isCovarianceMatrix: true,
  });
  it('loadings', () => {
    const loadings = pca
      .getLoadings()
      .to2DArray()
      .map((x) => x.map((y) => Math.abs(y)));
    expect(loadings).toBeDeepCloseTo(expectedLoadingsSquare, 3);
  });
});

describe('iris dataset and nipals', () => {
  const pca = new PCA(iris, {
    scale: true,
    method: 'NIPALS',
    nCompNIPALS: 4,
    isCovarianceMatrix: false,
  });

  it('loadings', () => {
    const loadings = pca
      .getLoadings()
      .to2DArray()
      .map((x) => x.map((y) => Math.abs(y)));
    expect(loadings).toBeDeepCloseTo(
      expectedLoadingsNIPALS.map((x) => x.map((y) => Math.abs(y))),
      3,
    );
  });

  it('loadings should be orthogonal', () => {
    const m = pca.getLoadings().transpose().mmul(pca.getLoadings()).round();
    expect(m.sub(Matrix.eye(4, 4)).sum()).toBe(0);
  });

  it('eigenvalues', () => {
    const eigenvalues = pca.getEigenvalues();
    expect(eigenvalues.map((x) => Math.sqrt(x))).toBeDeepCloseTo(
      [20.853205, 11.67007, 4.676192, 1.756847],
      6,
    );
  });

  it('scores', () => {
    const scores = pca.predict(iris);
    expect(scores.get(0, 0)).toBeCloseTo(-2.25714118, 6);
    expect(scores.get(0, 1)).toBeCloseTo(0.478423832, 6);
  });

  it('scores may be scaled', () => {
    const scores = pca.predict(iris);
    const eigenvalues = pca.getStandardDeviations();
    const scaledScores = scores.divRowVector(eigenvalues);
    expect(scaledScores.get(0, 0)).toBeCloseTo(-0.1082392451, 6);
  });

  it('X may be recomputed', () => {
    const U = pca.predict(iris);
    const V = pca.getLoadings();
    const S = pca.getEigenvalues();

    // we scale the scores
    const SU = U.divRowVector(S);
    // we recompute X
    const RX = SU.mmul(Matrix.diag(S)).mmul(V);
    expect(RX.get(0, 0)).toBeCloseTo(-0.89767388, 6);
  });

  it('explained variance', () => {
    const R2 = pca.getExplainedVariance();
    expect(R2).toBeDeepCloseTo(
      [0.729624454, 0.228507618, 0.036689219, 0.005178709],
      4,
    );
  });
});

describe('iris dataset and nipals default nCompNIPALS', () => {
  const pca = new PCA(iris, {
    scale: true,
    method: 'NIPALS',
    isCovarianceMatrix: false,
  });

  it('eigenvalues', () => {
    const sd = pca.getStandardDeviations();
    expect(sd).toBeDeepCloseTo([20.853205, 11.67007], 6);
  });

  it('prediction', () => {
    const pred = pca.predict(iris.slice(0, 2));
    expect(pred.to2DArray()).toBeDeepCloseTo(
      [
        [-2.257, 0.478],
        [-2.074, -0.672],
      ],
      3,
    );
  });
});
