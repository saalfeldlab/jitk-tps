/*-
 * #%L
 * JavaITK thin plate spline.
 * %%
 * Copyright (C) 2014 - 2022 Howard Hughes Medical Institute.
 * %%
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *      http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 * #L%
 */
package jitk.spline;

import java.io.Serializable;
import java.util.Arrays;

import org.ejml.data.DMatrix1Row;
import org.ejml.data.DMatrixD1;
import org.ejml.data.DMatrixRMaj;
import org.ejml.dense.row.CommonOps_DDRM;
import org.ejml.dense.row.NormOps_DDRM;
import org.ejml.dense.row.factory.LinearSolverFactory_DDRM;
import org.ejml.interfaces.linsol.LinearSolverDense;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;


/**
 * Implements an n-dimensional thin plate spline transform.
 * Began as a port of itk's itkKernelTransform.hxx
 * <p>
 * M. H. Davis, a Khotanzad, D. P. Flamig, and S. E. Harms, “A physics-based
 * coordinate transformation for 3-D image matching.,” IEEE Trans. Med. Imaging,
 * vol. 16, no. 3, pp. 317–28, Jun. 1997.
 *
 * @author Kitware (ITK)
 * @author John Bogovic
 *
 */
public class ThinPlateR2LogRSplineKernelTransform implements Serializable
{

	private static final long serialVersionUID = -972934724062617822L;

	protected final int ndims;

	protected DMatrix1Row dMatrix;

	protected double[][] aMatrix;

	protected double[] bVector;

	protected double stiffness = 0.0; // reasonable values take the range [0.0, 0.5]

	protected boolean wMatrixComputeD = false;

	protected boolean computeAffine = true;

	protected int nLandmarks;

	protected final double[][] sourceLandmarks;

	// where each source landmark maps to, computed on first use
	private transient volatile double[][] transformedLandmarks;

	protected double[] weights; // TODO: make the weights do something :-P

	protected double[] tmpDisplacement;

	protected static final double EPS = 1e-8;

	final DMatrix1Row I; // identity matrix (ndims x ndims)
	final DMatrixD1 tmp; // (ndims x ndims) matrix for temporary storage

	protected static Logger logger = LoggerFactory.getLogger(
			ThinPlateR2LogRSplineKernelTransform.class );

	/*
	 * Constructs an identity thin plate spline transform
	 */
	public ThinPlateR2LogRSplineKernelTransform( final int ndims )
	{
		this.ndims = ndims;
		sourceLandmarks = null;
		nLandmarks = 0;
		tmpDisplacement = new double[ ndims ];

		I = buildIdentity(ndims);
		tmp = new DMatrixRMaj( ndims, ndims );
	}

	public ThinPlateR2LogRSplineKernelTransform( final int ndims,
			final double[][] srcPts, final double[][] tgtPts )
	{
		this( ndims, srcPts, tgtPts, true );
	}

	public ThinPlateR2LogRSplineKernelTransform( final int ndims,
			final float[][] srcPts, final float[][] tgtPts )
	{
		this( ndims, srcPts, tgtPts, true );
	}

	/*
	 * Constructor with point matches
	 */
	public ThinPlateR2LogRSplineKernelTransform( final int ndims,
			final double[][] srcPts, final double[][] tgtPts, boolean computeAffine )
	{
		this.ndims = ndims;
		this.sourceLandmarks = srcPts;
		this.computeAffine = computeAffine;

		if ( sourceLandmarks != null && sourceLandmarks.length > 0 )
			nLandmarks = srcPts[ 0 ].length;
		else
			nLandmarks = 0;

		I = buildIdentity( ndims );
		tmp = new DMatrixRMaj( ndims, ndims );

		computeW( buildDisplacements( tgtPts ) );
	}

	/*
	 * Constructor with point matches
	 */
	public ThinPlateR2LogRSplineKernelTransform( final int ndims, final float[][] srcPts,
			final float[][] tgtPts, boolean computeAffine )
	{
		this.ndims = ndims;
		this.computeAffine = computeAffine;
		sourceLandmarks = new double[ ndims ][ nLandmarks ];

		if ( sourceLandmarks != null && sourceLandmarks.length > 0 )
			nLandmarks = srcPts[ 0 ].length;
		else
			nLandmarks = 0;

		for ( int i = 0; i < nLandmarks; ++i )
		{
			for ( int d = 0; d < ndims; ++d )
			{
				sourceLandmarks[ d ][ i ] = srcPts[ d ][ i ];
			}
		}

		I = buildIdentity( ndims );
		tmp = new DMatrixRMaj( ndims, ndims );

		computeW( buildDisplacements( tgtPts ) );
	}

	/**
	 * Constructor with weiDMatrixghted point matches
	 *
	 * @param ndims num dimensions
	 * @param srcPts source points
	 * @param tgtPts target points
	 * @param weights point weights
	 */
	public ThinPlateR2LogRSplineKernelTransform( final int ndims,
			final double[][] srcPts, final double[][] tgtPts, final double[] weights )
	{
		this( ndims, srcPts, tgtPts );
		setWeights( weights );
	}

	/**
	 * Constructor with transformation parameters. aMatrix and bVector are
	 * allowed to be null
	 *
	 * @param srcPts source points
	 * @param aMatrix A matrix
	 * @param bVector b vector
	 * @param dMatrixData D matrix
	 */
	public ThinPlateR2LogRSplineKernelTransform( final double[][] srcPts,
			final double[][] aMatrix, final double[] bVector,
			final double[] dMatrixData )
	{
		ndims = srcPts.length;

		if ( srcPts != null && srcPts.length > 0 )
			nLandmarks = srcPts[ 0 ].length;
		else
			nLandmarks = 0;

		this.sourceLandmarks = srcPts;
		this.aMatrix = aMatrix;
		this.bVector = bVector;

		I = buildIdentity( ndims );
		tmp = new DMatrixRMaj( ndims, ndims );


		dMatrix = new DMatrixRMaj( ndims, nLandmarks );
		dMatrix.setData( dMatrixData );
	}

	private static DMatrixRMaj buildIdentity( final int ndims )
	{
		final DMatrixRMaj I = new DMatrixRMaj( ndims, ndims );
		CommonOps_DDRM.setIdentity(I);
		return I;
	}

	public int getNumLandmarks()
	{
		return this.nLandmarks;
	}

	public int getNumDims()
	{
		return ndims;
	}

	public double[][] getSourceLandmarks()
	{
		return sourceLandmarks;
	}

	public double[][] getAffine()
	{
		return aMatrix;
	}

	public double[] getTranslation()
	{
		return bVector;
	}

	public double[] getKnotWeights()
	{
		return dMatrix.getData();
	}

	/**
	 * Sets the weights. Checks that the length matches the number of landmarks.
	 */
	protected void setWeights( final double[] weights )
	{
		// make sure the length matches number
		// of landmarks
		if ( weights == null ) { return; }
		if ( weights.length != this.nLandmarks )
		{
			this.weights = weights;
		}
		else
		{
			logger.error( "weights have length (" + weights.length
					+ ") but tmust have length equal to number of landmarks "
					+ this.nLandmarks );
		}
	}

	public void setDoAffine( final boolean estimateAffine )
	{
		this.computeAffine = estimateAffine;
	}

	protected DMatrixRMaj computeReflexiveG()
	{
		final DMatrixRMaj gMatrix = new DMatrixRMaj( ndims, ndims );
		CommonOps_DDRM.fill( gMatrix, 0 );
		for ( int i = 0; i < ndims; i++ )
		{
			gMatrix.set( i, i, stiffness );
		}
		return gMatrix;
	}

	public static double normSqrd( final double[] v )
	{
		double nrm = 0;
		for ( int i = 0; i < v.length; i++ )
		{
			nrm += v[ i ] * v[ i ];
		}
		return nrm;
	}

	public DMatrixRMaj buildDisplacements( double[][] targetLandmarks )
	{
		DMatrixRMaj yMatrix;
		if ( computeAffine )
			yMatrix = new DMatrixRMaj( ndims * (nLandmarks + ndims + 1), 1 );
		else
			yMatrix = new DMatrixRMaj( ndims * nLandmarks, 1 );


		// for (int i = 0; i < nLandmarks; i++) {
		int i = 0;
		while ( i < nLandmarks )
		{
			for ( int j = 0; j < ndims; j++ )
			{
				yMatrix.set( i * ndims + j, 0,
						(targetLandmarks[ j ][ i ] - sourceLandmarks[ j ][ i ]) );
			}
			i++;
		}
		if ( computeAffine )
		{
			for ( i = 0; i < ndims * (ndims + 1); i++ )
			{
				yMatrix.set( nLandmarks * ndims + i, 0, 0 );
			}
		}

		return yMatrix;
	}

	public DMatrixRMaj buildDisplacements( float[][] targetLandmarks )
	{
		DMatrixRMaj yMatrix;
		if ( computeAffine )
			yMatrix = new DMatrixRMaj( ndims * (nLandmarks + ndims + 1), 1 );
		else
			yMatrix = new DMatrixRMaj( ndims * nLandmarks, 1 );


		// for (int i = 0; i < nLandmarks; i++) {
		int i = 0;
		while ( i < nLandmarks )
		{
			for ( int j = 0; j < ndims; j++ )
			{
				yMatrix.set( i * ndims + j, 0,
						(targetLandmarks[ j ][ i ] - sourceLandmarks[ j ][ i ]) );
			}
			i++;
		}
		if ( computeAffine )
		{
			for ( i = 0; i < ndims * (ndims + 1); i++ )
			{
				yMatrix.set( nLandmarks * ndims + i, 0, 0 );
			}
		}

		return yMatrix;
	}

	/**
	 * The main workhorse method.
	 * <p>
	 * Implements Equation (5) in Davis et al. and calls reorganizeW.
	 * <p>
	 * Dispatches to {@link #computeWReduced} when the kernel matrix G is a
	 * scalar multiple of the identity - see {@link #hasScalarKernel} - and to
	 * {@link #computeWGeneral}, which builds and factors the full L matrix,
	 * otherwise. Both compute the same D, A and b from the same y; the reduced
	 * path is a change of arithmetic, not of definition.
	 *
	 * @param yMatrix the y matrix
	 */
	protected void computeW( final DMatrixRMaj yMatrix )
	{
		if ( hasScalarKernel() )
			computeWReduced( yMatrix );
		else
			computeWGeneral( yMatrix );
	}

	/**
	 * Solves the system in its full {@code ndims * ( nLandmarks + ndims + 1 )}
	 * square form, by way of {@link #computeL}, {@link #computeK},
	 * {@link #computeP} and {@link #reorganizeW}.
	 * <p>
	 * This is the original implementation of {@link #computeW}, and is what
	 * still runs for any subclass that customizes how the system is built. It
	 * makes no assumption about the form of the kernel.
	 *
	 * @param yMatrix the y matrix
	 */
	protected void computeWGeneral( final DMatrixRMaj yMatrix )
	{

		final DMatrixRMaj kMatrix;
		final DMatrixRMaj pMatrix;
		final DMatrixRMaj wMatrix;

		/**
		 * INITIALIZE MATRICES
		 */
		dMatrix = new DMatrixRMaj( ndims, nLandmarks );
		kMatrix = new DMatrixRMaj( ndims * nLandmarks, ndims * nLandmarks );

		if ( computeAffine )
		{
			aMatrix = new double[ ndims ][ ndims ];
			bVector = new double[ ndims ];

			pMatrix = new DMatrixRMaj( ( ndims * nLandmarks ),
					( ndims * ( ndims + 1 ) ) );

			wMatrix = new DMatrixRMaj( ( ndims * nLandmarks ) + ndims * ( ndims + 1 ), 1 );

		}
		else
		{
			// we dont need the P matrix and L can point
			// directly to K rather than itself being initialized

			// the W matrix won't hold the affine component
			wMatrix = new DMatrixRMaj( ndims * nLandmarks, 1 );
			pMatrix = null;
		}

		final DMatrixRMaj lMatrix = computeL( kMatrix, pMatrix );

		final LinearSolverDense< DMatrixRMaj > solver;
		if ( nLandmarks < ndims * ndims )
		{
			logger.debug( "pseudo inverse solver" );
			solver = LinearSolverFactory_DDRM.pseudoInverse( false );
		}
		else
		{
			logger.debug( "linear solver" );
			solver = LinearSolverFactory_DDRM.linear( lMatrix.numCols );
		}

		// solve linear system
		solver.setA( lMatrix );
		solver.solve( yMatrix, wMatrix );

		reorganizeW( wMatrix );

	}

	/**
	 * Solves the same system as {@link #computeWGeneral}, but in the reduced
	 * form its Kronecker structure permits.
	 * <p>
	 * When G is a scalar multiple of the identity - as it is for this kernel,
	 * where {@code computeG} builds {@code r2Logr( r ) * I} and
	 * {@code computeReflexiveG} builds {@code stiffness * I} - every
	 * {@code ndims x ndims} block of L is too, so
	 *
	 * <pre>
	 * L == Lsmall (x) I_ndims
	 * </pre>
	 *
	 * for an {@code ( nLandmarks + ndims + 1 )} square Lsmall. Since y is
	 * ordered landmark-major and dimension-minor, reshaping it to
	 * {@code n x ndims} turns {@code L w == y} into
	 * {@code Lsmall * Wsmall == Ysmall}: the same solve with {@code ndims}
	 * right hand sides, on a matrix {@code ndims} times smaller in each
	 * direction. That is {@code ndims^2} less memory and about
	 * {@code ndims^3} fewer flops - 8x in 2d, 27x in 3d.
	 * <p>
	 * The dimensions never couple, so this is not an approximation: the
	 * results are bit-identical to the full solve, since elimination on the
	 * expanded matrix performs the same scalar operations on each of the
	 * {@code ndims} interleaved copies. See {@code doc/kronecker-reduction.md}
	 * for the derivation, and {@code KroneckerReduction} in the test sources
	 * for the check.
	 *
	 * @param yMatrix the y matrix, in the same full-length layout that
	 *            {@link #buildDisplacements} produces
	 */
	protected void computeWReduced( final DMatrixRMaj yMatrix )
	{
		final int n = computeAffine ? nLandmarks + ndims + 1 : nLandmarks;

		dMatrix = new DMatrixRMaj( ndims, nLandmarks );
		if ( computeAffine )
		{
			aMatrix = new double[ ndims ][ ndims ];
			bVector = new double[ ndims ];
		}

		final DMatrixRMaj lMatrix = computeLReduced( n );

		// y is ordered landmark-major / dimension-minor and its trailing
		// entries are the ndims * ( ndims + 1 ) zeros of the affine block, so
		// reinterpreting its data as n x ndims *is* the reduction of the right
		// hand side - no arithmetic, just a reshape
		final DMatrixRMaj yReduced = new DMatrixRMaj( n, ndims );
		System.arraycopy( yMatrix.getData(), 0, yReduced.getData(), 0, n * ndims );

		final LinearSolverDense< DMatrixRMaj > solver;
		if ( nLandmarks < ndims * ndims )
		{
			logger.debug( "pseudo inverse solver" );

			// NB: the pseudo-inverse of a Kronecker product is the Kronecker
			// product of the pseudo-inverses, so the minimum norm least
			// squares solution reduces just as the exact solution does
			solver = LinearSolverFactory_DDRM.pseudoInverse( false );
		}
		else
		{
			logger.debug( "linear solver" );
			solver = LinearSolverFactory_DDRM.linear( lMatrix.numCols );
		}

		final DMatrixRMaj wMatrix = new DMatrixRMaj( n, ndims );
		solver.setA( lMatrix );
		solver.solve( yReduced, wMatrix );

		reorganizeWReduced( wMatrix );
	}

	/**
	 * Builds Lsmall, the {@code n} square matrix that the full L is the
	 * Kronecker product of with {@code I_ndims}. The counterpart of
	 * {@link #computeL}, {@link #computeK} and {@link #computeP} taken
	 * together.
	 * <p>
	 * Entry {@code (i,j)} of the upper left {@code nLandmarks} square block is
	 * the scalar {@code computeG} would have scaled the identity by, and its
	 * diagonal is the {@code stiffness} of {@code computeReflexiveG}. When the
	 * affine part is estimated, {@code P = [ srcPts^T | 1 ]} occupies the last
	 * {@code ndims + 1} columns, {@code P^T} the last rows, and the corner is
	 * zero.
	 *
	 * @param n the size of the reduced system
	 * @return the reduced system matrix
	 */
	protected DMatrixRMaj computeLReduced( final int n )
	{
		final DMatrixRMaj lMatrix = new DMatrixRMaj( n, n );
		final double[] res = new double[ ndims ];

		for ( int i = 0; i < nLandmarks; i++ )
		{
			lMatrix.set( i, i, stiffness );

			// K is symmetric, so only the upper triangle is computed
			for ( int j = i + 1; j < nLandmarks; j++ )
			{
				srcPtDisplacement( i, j, res );

				// NB: evaluated exactly as computeG does, square root and all,
				// so that this path agrees with the full solve to the last
				// bit. r2LogrFromDisplacement is cheaper but perturbs the low
				// bits, and building K is O( nLandmarks^2 ) against an
				// O( nLandmarks^3 ) solve, so this is not where the time goes.
				final double g = r2Logr( Math.sqrt( normSqrd( res ) ) );
				lMatrix.set( i, j, g );
				lMatrix.set( j, i, g );
			}

			if ( computeAffine )
			{
				for ( int d = 0; d < ndims; d++ )
				{
					lMatrix.set( i, nLandmarks + d, sourceLandmarks[ d ][ i ] );
					lMatrix.set( nLandmarks + d, i, sourceLandmarks[ d ][ i ] );
				}

				lMatrix.set( i, nLandmarks + ndims, 1.0 );
				lMatrix.set( nLandmarks + ndims, i, 1.0 );
			}
		}

		return lMatrix;
	}

	/**
	 * Copies the reduced solution into the D, A and b matrices. The
	 * counterpart of {@link #reorganizeW}.
	 * <p>
	 * Row {@code i} holds the knot weights for landmark {@code i}. The next
	 * {@code ndims} rows hold the affine matrix <em>transposed</em>:
	 * {@link #reorganizeW} walks the full solution vector with the column
	 * index outermost, so {@code aMatrix[i][j]} lands in row
	 * {@code nLandmarks + j}, column {@code i}. The last row is the
	 * translation.
	 *
	 * @param wMatrix the reduced solution, {@code n x ndims}
	 */
	protected void reorganizeWReduced( final DMatrixRMaj wMatrix )
	{
		// the deformable (non-affine) part of the transform
		for ( int i = 0; i < nLandmarks; i++ )
			for ( int d = 0; d < ndims; d++ )
				dMatrix.set( d, i, wMatrix.get( i, d ) );

		if ( computeAffine )
		{
			// the affine part of the transform
			for ( int j = 0; j < ndims; j++ )
				for ( int i = 0; i < ndims; i++ )
					aMatrix[ i ][ j ] = wMatrix.get( nLandmarks + j, i );

			// the translation part of the transform
			for ( int d = 0; d < ndims; d++ )
				bVector[ d ] = wMatrix.get( nLandmarks + ndims, d );
		}
	}

	/**
	 * Whether the kernel matrix G is a scalar multiple of the identity for
	 * this instance, which is what {@link #computeWReduced} needs in order to
	 * be equivalent to {@link #computeWGeneral}.
	 * <p>
	 * It holds for this class, whose {@code computeG} builds
	 * {@code r2Logr( r ) * I}. It need not hold for a subclass: ITK's elastic
	 * body spline, for instance, has a genuinely matrix-valued G. So this
	 * returns false for any subclass that overrides {@code computeG},
	 * {@code computeReflexiveG}, or any of the methods that assemble or read
	 * back the system - such a subclass keeps the original code path exactly,
	 * and its overrides keep being called.
	 * <p>
	 * A subclass that customizes those methods but keeps a scalar kernel can
	 * override this to return true and opt back in, provided its
	 * {@code computeG} is equivalent to a scalar times the identity and its
	 * {@code reorganizeW} keeps the ordering this class documents.
	 *
	 * @return true if the reduced solve applies
	 */
	protected boolean hasScalarKernel()
	{
		return SCALAR_KERNEL.get( getClass() ).booleanValue();
	}

	/**
	 * Cached per concrete class, since it depends only on which methods that
	 * class overrides.
	 */
	private static final ClassValue< Boolean > SCALAR_KERNEL = new ClassValue< Boolean >()
	{
		@Override
		protected Boolean computeValue( final Class< ? > type )
		{
			final boolean customized =
					isOverridden( type, "computeG", double[].class, DMatrixRMaj.class )
					|| isOverridden( type, "computeReflexiveG" )
					|| isOverridden( type, "computeK", DMatrixRMaj.class )
					|| isOverridden( type, "computeP", DMatrixD1.class )
					|| isOverridden( type, "computeL", DMatrixRMaj.class, DMatrixRMaj.class )
					|| isOverridden( type, "reorganizeW", DMatrixRMaj.class );

			return Boolean.valueOf( !customized );
		}
	};

	/**
	 * Whether any class below this one in the hierarchy declares the given
	 * method.
	 *
	 * @param type the concrete class
	 * @param name the method name
	 * @param params the method's parameter types
	 * @return true if the method is overridden
	 */
	private static boolean isOverridden( final Class< ? > type, final String name, final Class< ? >... params )
	{
		for ( Class< ? > c = type; c != null && c != ThinPlateR2LogRSplineKernelTransform.class; c = c.getSuperclass() )
		{
			try
			{
				c.getDeclaredMethod( name, params );
				return true;
			}
			catch ( final NoSuchMethodException e )
			{}
		}

		return false;
	}

	protected DMatrixRMaj computeL(final DMatrixRMaj kMatrix, final DMatrixRMaj pMatrix)
	{
		computeK( kMatrix );

		// fill P matrix if the affine parameters need to be computed
		if ( computeAffine )
		{
			computeP( pMatrix );

			final DMatrixRMaj lMatrix = new DMatrixRMaj( ndims * ( nLandmarks + ndims + 1 ),
					ndims * ( nLandmarks + ndims + 1 ) );

			CommonOps_DDRM.insert( kMatrix, lMatrix, 0, 0 );
			CommonOps_DDRM.insert( pMatrix, lMatrix, 0, kMatrix.getNumCols() );
			CommonOps_DDRM.transpose( pMatrix );

			CommonOps_DDRM.insert( pMatrix, lMatrix, kMatrix.getNumRows(), 0 );
			CommonOps_DDRM.insert( kMatrix, lMatrix, 0, 0 );
			// P matrix should be zero if points are already affinely aligned
			// bottom left O2 is already zeros after initializing 'lMatrix'

			return lMatrix;
		}
		else
		{
			// in this case the L matrix
			// consists only of the K block.
			return kMatrix;
		}

	}

	protected void computeP(final DMatrixD1 pMatrix)
	{

		int i = 0;
		while ( i < nLandmarks )
		{
			for ( int d = 0; d < ndims; d++ )
			{
				CommonOps_DDRM.scale( sourceLandmarks[ d ][ i ], I, tmp );
				CommonOps_DDRM.insert( tmp, pMatrix, i * ndims, d * ndims );
			}
			CommonOps_DDRM.insert( I, pMatrix, i * ndims, ndims * ndims );
			i++;
		}
	}

	/**
	 * Builds the K matrix from landmark points and G matrix.
	 * @param kMatrix the k matrix
	 */
	protected void computeK(final DMatrixRMaj kMatrix)
	{
		final double[] res = new double[ ndims ];

		int i = 0;

		final DMatrixRMaj Gbase = computeReflexiveG();
		final DMatrixRMaj G = Gbase.copy();

		while ( i < nLandmarks )
		{
			CommonOps_DDRM.insert( Gbase, kMatrix, i * ndims, i * ndims );

			int j = i + 1;
			while ( j < nLandmarks )
			{
				srcPtDisplacement( i, j, res );
				computeG( res, G );

				CommonOps_DDRM.insert( G, kMatrix, i * ndims, j * ndims );
				CommonOps_DDRM.insert( G, kMatrix, j * ndims, i * ndims );

				j++;
			}
			i++;
		}
	}

	/**
	 * Copies data from the W matrix to the D, A, and b matrices which represent
	 * the deformable, affine and translational portions of the transformation,
	 * respectively.
	 * @param wMatrix the w matrix
	 */
	protected void reorganizeW(final DMatrixRMaj wMatrix)
	{
		// the deformable (non-affine) part of the transform
		int ci = 0;
		int i = 0;
		while ( i < nLandmarks )
		{
			for ( int d = 0; d < ndims; d++ )
			{
				dMatrix.set( d, i, wMatrix .get( ci, 0 ) );
				ci++;
			}
			i++;
		}

		// the affine part of the transform
		if ( computeAffine )
		{
			// the affine part of the transform
			for ( int j = 0; j < ndims; j++ )
				for ( i = 0; i < ndims; i++ )
				{
					aMatrix[ i ][ j ] = wMatrix.get( ci, 0 );
					ci++;
				}

			// the translation part of the transform
			for ( int k = 0; k < ndims; k++ )
			{
				bVector[ k ] = wMatrix.get( ci, 0 );
				ci++;
			}
		}
	}

	public void computeG( final double[] pt, final DMatrixRMaj mtx )
	{

		final double r = Math.sqrt( normSqrd( pt ) );
		final double nrm = r2Logr( r );

		CommonOps_DDRM.setIdentity( mtx );
		CommonOps_DDRM.scale( nrm, mtx );
	}

	public void computeG( final double[] pt, final DMatrixRMaj mtx, final double w )
	{

		computeG( pt, mtx );
		CommonOps_DDRM.scale( w, mtx );
	}

	public void computeDeformationContribution( final double[] thispt, final double[] result )
	{

		final double[] tmpDisplacement = new double[ ndims ];
		for ( int i = 0; i < ndims; ++i )
		{
			result[ i ] = 0;
			tmpDisplacement[ i ] = 0;
		}

		int di = 0;
		for ( int lnd = 0; lnd < nLandmarks; lnd++ )
		{
			srcPtDisplacement( lnd, thispt, tmpDisplacement );
			final double nrm = r2LogrFromDisplacement( tmpDisplacement );
			for ( int d = 0; d < ndims; d++ )
				result[ d ] += nrm * dMatrix.get( d, di );

			di++;
		}
	}

	/**
	 * The derivative of component j of the output point, with respect to x_d
	 * (the dth component of the vector) is:
	 *
	 * \sum_i D[ d, l ] G'( r ) ( x_j - l_ij ) / ( sqrt( N_l(p) ))
	 *
	 * where: D is the D matrix i indexes the landmarks N_l(p) is the squared
	 * euclidean norm between landmark l and point p l_ij is the jth component
	 * of landmark i G' is the derivative of the kernel function. for a TPS, the
	 * kernel function is (r^2)logr, the derivative wrt r of which is: r( 2logr
	 * + 1 )
	 *
	 * See the documentation for a derivation.
	 *
	 * @param p The point at which to evaluate the derivative
	 * @return The Jacobian matrix
	 */
	public double[][] r2LogrDerivative( final double[] p )
	{
		// derivativeMatrix[d][j] gives the derivative of component d with
		// respect to component j
		final double[][] derivativeMatrix = new double[ ndims ][ ndims ];
		final double[] tmpDisplacement = new double[ ndims ];
		Arrays.fill( tmpDisplacement, 0 );

		for ( int lnd = 0; lnd < nLandmarks; lnd++ )
		{
			srcPtDisplacement( lnd, p, tmpDisplacement );

			final double r2 = normSqrd( tmpDisplacement ); // squared radius
			final double r = Math.sqrt( r2 ); // radius

			// TODO if r2 is small or zero, there will be problems - put a
			// check in.
			// The check is below.
			// The continue statement is akin to term1 = 0.0.
			// This should be correct, but needs a double-checking
			final double term1;
			if ( r < EPS )
				continue;
			else
				term1 = r * (2 * Math.log( r ) + 1) / Math.sqrt( r2 );


			for ( int d = 0; d < ndims; d++ )
			{
				for ( int j = 0; j < ndims; j++ )
				{
					final double multiplier = term1 * (-tmpDisplacement[ j ]);
					derivativeMatrix[ d ][ j ] += multiplier * dMatrix.get( d, lnd );
				}
			}
		}

		return derivativeMatrix;
	}

	/**
	 * Computes the jacobian of this tranformation around the point p.
	 * <p>
	 * The result is stored in a new double array where element [ i ][ j ] gives
	 * the derivative of variable i with respect to variable j
	 *
	 * @param p the point
	 * @return the jacobian array
	 */
	public double[][] jacobian( final double[] p )
	{
		final double[][] D = r2LogrDerivative( p );

		if ( aMatrix != null )
		{
			for ( int i = 0; i < ndims; i++ )
				for ( int j = 0; j < ndims; j++ )
					if ( i == j )
						D[ i ][ j ] += 1 + aMatrix[ i ][ j ];
					else
						D[ i ][ j ] += aMatrix[ i ][ j ];
		}

		return D;
	}

	public void stepInDerivativeDirection( final double[][] derivative, final double[] start, final double[] dest, final double stepLength )
	{
		for ( int i = 0; i < ndims; i++ )
		{
			dest[ i ] = start[ i ];
			for ( int j = 0; j < ndims; j++ )
			{
				dest[ i ] = derivative[ i ][ j ] * stepLength;
			}
		}
	}

	public void printXfmBacks2d( final int maxx, final int maxy, final int delx, final int dely )
	{
		final double[] pt = new double[ 2 ];
		final double[] result = new double[ 2 ];
		for ( int x = 0; x < maxx; x += delx )
			for ( int y = 0; y < maxy; y += dely )
			{
				pt[ 0 ] = x;
				pt[ 1 ] = y;

				this.apply( pt, result );
				System.out.println( "( " + x + ", " + y + " )  ->  ( " + result[ 0 ] + ", " + result[ 0 ] + " )" );
			}
	}

	/**
	 * Transforms the input point according to the affine part of the thin plate
	 * spline stored by this object.
	 *
	 * @param pt the point to be transformed
	 * @return the transformed point
	 */
	public double[] transformPointAffine( final double[] pt )
	{

		final double[] result = new double[ ndims ];
		// affine part
		for ( int i = 0; i < ndims; i++ )
		{
			for ( int j = 0; j < ndims; j++ )
			{
				result[ i ] += aMatrix[ i ][ j ] * pt[ j ];
			}
		}

		// translational part
		for ( int i = 0; i < ndims; i++ )
		{
			result[ i ] += bVector[ i ] + pt[ i ];
		}

		return result;
	}

	public void apply( final double[] pt, final double[] result )
	{
		apply( pt, result, false );
	}

	/**
	 * Transform a source vector pt into a target vector result. pt and result
	 * must NOT be the same vector.
	 *
	 * @param pt the point
	 * @param result the result
	 * @param debug do debug
	 */
	public void apply( final double[] pt, final double[] result, final boolean debug )
	{
		if( dMatrix == null )
		{
			for ( int j = 0; j < ndims; j++ )
				result[ j ] = pt[ j ];

			return;
		}

		computeDeformationContribution( pt, result );

		if ( aMatrix != null )
		{
			// affine part
			for ( int i = 0; i < ndims; i++ )
				for ( int j = 0; j < ndims; j++ )
				{
					result[ i ] += aMatrix[ i ][ j ] * pt[ j ];
				}
		} else
		{
			for ( int i = 0; i < ndims; i++ )
			{
				result[ i ] += pt[ i ];
			}
		}

		if ( bVector != null )
		{
			// translational part
			for ( int i = 0; i < ndims; i++ )
			{
				result[ i ] += bVector[ i ] + pt[ i ];
			}
		}

	}

	/**
	 * Transforms the input point according to the thin plate spline stored by
	 * this object.
	 *
	 * @param pt the point to be transformed
	 * @return the transformed point
	 */
	public double[] apply( final double[] pt )
	{
		final double[] result = new double[ ndims ];

		apply( pt, result );

		return result;
	}

	/**
	 * Transform pt in place.
	 *
	 * @param pt the point
	 */
	public void applyInPlace( final double[] pt )
	{

		final double[] tmp = new double[ ndims ];
		apply( pt, tmp );

		for ( int i = 0; i < ndims; ++i )
		{
			pt[ i ] = tmp[ i ];
		}
	}

	/**
	 * Returns the index of the target landmark closest to the input point as well
	 * as the distance to that landmark.
	 *
	 * @param target the point
	 * @return a pair containing the closest landmark point and its squared
	 *         distance to that landmark
	 */
	public IndexDistancePair closestTargetLandmarkAndDistance( final double[] target )
	{
		int idx = -1;
		double distSqr = Double.MAX_VALUE;
		double thisDist = 0.0;

		final double[] err = new double[ this.ndims ];

		for ( int l = 0; l < this.nLandmarks; l++ )
		{
			tgtPtDisplacement( l, target, err );
			thisDist = normSqrd( err );

			if ( thisDist < distSqr )
			{
				distSqr = thisDist;
				idx = l;
			}
		}

		return new IndexDistancePair( idx, distSqr );
	}

	private static class IndexDistancePair
	{
		final int index;
		final double distance;

		public IndexDistancePair( final int i, final double d )
		{
			this.index = i;
			this.distance = d;
		}

	}

	/**
	 * Approximates the inverse of the input target point by taking the best of several
	 * available approximation methods.
	 *
	 * @param target the target point
	 * @return the approximate inverse point
	 */
	public double[] initialGuessAtInverse( final double[] target  )
	{
		final IndexDistancePair lmAndDist = closestTargetLandmarkAndDistance( target );
		logger.trace( "nearest landmark error: " + lmAndDist.distance );

		double[] initialGuess;
		final int idx = lmAndDist.index;
		logger.trace( "initial guess by landmark: " + idx );

		initialGuess = new double[ ndims ];
		for ( int i = 0; i < ndims; i++ )
			initialGuess[ i ] = sourceLandmarks[ i ][ idx ];

		logger.trace( "initial guess by affine " );
		final double[] initialGuessAffine;
		if( this.aMatrix != null )
			initialGuessAffine = inverseGuessAffineInv( target );
		else
			initialGuessAffine = target;

		final double[] resL = apply( initialGuess );
		final double[] resA = apply( initialGuessAffine );

		for ( int i = 0; i < ndims; i++ )
		{
			resL[ i ] -= target[ i ];
			resA[ i ] -= target[ i ];
		}

		final double errL = normSqrd( resL );
		final double errA = normSqrd( resA );

		logger.trace( "landmark guess error: " + errL );
		logger.trace( "affine guess error  : " + errA );

		if ( errA < errL )
		{
			logger.trace( "Using affine initialization" );
			initialGuess = initialGuessAffine;
		}
		else
		{
			logger.trace( "Using landmark initialization" );
		}

		return initialGuess;
	}

	/**
	 * Quickly approximates the inverse of the input target point,
	 * using the affine portion of the transform only.
	 *
	 * @param target a point in the target space
	 * @return approximate inverse
	 */
	public double[] inverseGuessAffineInv( final double[] target )
	{
		// Here, mtx is A + I
		final DMatrixRMaj mtx = new DMatrixRMaj( ndims + 1, ndims + 1 );
		final DMatrixRMaj vec = new DMatrixRMaj( ndims + 1, 1 );
		for ( int i = 0; i < ndims; i++ )
		{
			for ( int j = 0; j < ndims; j++ )
			{
				if ( i == j )
					mtx.set( i, j, 1 + aMatrix[ i ][ j ] );
				else
					mtx.set( i, j, aMatrix[ i ][ j ] );
			}
			mtx.set( i, ndims, bVector[ i ] );
			vec.set( i, 0, target[ i ] );
		}
		mtx.set( ndims, ndims, 1.0 );
		vec.set( ndims, 0, 1.0 );

		final DMatrixRMaj res = new DMatrixRMaj( ndims + 1, 1 );

		CommonOps_DDRM.solve( mtx, vec, res );

		final DMatrixRMaj test = new DMatrixRMaj( ndims + 1, 1 );
		CommonOps_DDRM.mult( mtx, res, test );

		logger.trace( "test result: " + test );

		final double[] resOut = new double[ ndims ];
		System.arraycopy( res.data, 0, resOut, 0, ndims );

		return resOut;
	}

	/**
	 * Computes the inverse of this transformation.
	 *
	 * @param target the target point
	 * @param result array in which to store the result
	 * @param tolerance the desired precision - must be greater than zero
	 * @param maxIters maximum number of iterations
	 * @return true if the result is within the specified tolerance, false otherwise
	 */
	public double inverse( final double[] target, final double[] result, final double tolerance, final int maxIters )
	{
		assert tolerance > 0.0;

		final double[] guess = initialGuessAtInverse( target );
		final double error = inverseTol( target, guess, tolerance, maxIters );

		for ( int d = 0; d < ndims; d++ )
			result[ d ] = guess[ d ];

		return error;
	}

	/**
	 * Computes the inverse of this transformation.  Performs a maximum of 100,000 iterations,
	 * returning whatever the estimate is at that point.
	 *
	 * @param target the target point
	 * @param tolerance the desired precision - must be greater than zero
	 * @return the result of applying the inverse transform to the target point
	 */
	public double[] inverse( final double[] target, final double tolerance )
	{
		final double[] out = new double[ ndims ];
		inverse( target, out, tolerance, 100000 );
		return out;
	}

	public double inverseTol( final double[] target, final double[] guess, final double tolerance, final int maxIters )
	{
		// TODO - have a flag in the apply method to also return the derivative
		// if requested
		// to prevent duplicated effort

		final double c = 0.0001;
		final double beta = 0.7;
		double error = 999 * tolerance;
		double[][] mtx;
		final double[] guessXfm = new double[ ndims ];

		apply( guess, guessXfm );
		mtx = jacobian( guess );

		final TransformInverseGradientDescent inv = new TransformInverseGradientDescent( ndims, this );
		inv.setTarget( target );
		inv.setEstimate( guess );
		inv.setEstimateXfm( guessXfm );
		inv.setJacobian( mtx );

		error = inv.getError();
		double t0 = error;
		double t = 1.0;

		int k = 0;
		while ( error >= tolerance && k < maxIters )
		{
			logger.trace( "iteration : " + k );

			mtx = jacobian( guess );
			inv.setJacobian( mtx );
			inv.computeDirection();

			logger.trace( "initial step size: " + t0 );
			t = inv.backtrackingLineSearch( c, beta, 15, t0 );
			logger.trace( "final step size  : " + t );

			if ( t == 0.0 )
				break;

			inv.updateEstimate( t );
			inv.updateError();

			TransformInverseGradientDescent.copyVectorIntoArray( inv.getEstimate(), guess );
			apply( guess, guessXfm );

			t0 = error;

			inv.setEstimateXfm( guessXfm );
			error = inv.getError();

			logger.trace( "guess       : " + XfmUtils.printArray( guess ) );
			logger.trace( "guessXfm    : " + XfmUtils.printArray( guessXfm ) );
			logger.trace( "error vector: " + XfmUtils.printArray( inv.getErrorVector().data ) );
			logger.trace( "error       : " + NormOps_DDRM.normP2( inv.getErrorVector() ) );
			logger.trace( "abs error   : " + error );
			logger.trace( "" );

			k++;
		}
		return error;
	}

	/**
	 * Computes the displacement between the i^th and j^th source points.
	 *
	 * Stores the result in the input array 'res' Does not validate inputs.
	 *
	 * @param i first index
	 * @param j second index
	 * @param res result
	 */
	protected void srcPtDisplacement( final int i, final int j,
			final double[] res )
	{
		for ( int d = 0; d < ndims; d++ )
		{
			res[ d ] = sourceLandmarks[ d ][ i ] - sourceLandmarks[ d ][ j ];
		}
	}

	/**
	 * Computes the displacement between the i^th source point and the input
	 * point.
	 *
	 * Stores the result in the input array 'res'. Does not validate inputs.
	 *
	 * @param i first index
	 * @param pt the point
	 * @param res the result
	 */
	protected void srcPtDisplacement( final int i, final double[] pt,
			final double[] res )
	{
		for ( int d = 0; d < ndims; d++ )
		{
			res[ d ] = sourceLandmarks[ d ][ i ] - pt[ d ];
		}
	}

	/**
	 * Computes the displacement between the transformed i^th source point and
	 * the input point.
	 *
	 * Stores the result in the input array 'res'. Does not validate inputs.
	 *
	 * @param i landmark index
	 * @param pt the point, in target space
	 * @param res the result
	 */
	protected void tgtPtDisplacement( final int i, final double[] pt,
			final double[] res )
	{
		final double[] landmark = getTransformedLandmarks()[ i ];
		for ( int d = 0; d < ndims; d++ )
			res[ d ] = landmark[ d ] - pt[ d ];
	}

	/**
	 * Returns the images of the source landmarks under this transform, indexed
	 * [ landmark ][ dimension ]. Concurrent first calls may repeat the work,
	 * but are safe.
	 */
	private double[][] getTransformedLandmarks()
	{
		double[][] result = transformedLandmarks;
		if ( result == null )
		{
			result = new double[ nLandmarks ][ ndims ];
			final double[] pt = new double[ ndims ];
			for ( int l = 0; l < nLandmarks; l++ )
			{
				for ( int d = 0; d < ndims; d++ )
					pt[ d ] = sourceLandmarks[ d ][ l ];
				apply( pt, result[ l ] );
			}
			transformedLandmarks = result;
		}
		return result;
	}

	public static double r2Logr( final double r )
	{
		double nrm = 0;
		if ( r > EPS )
		{
			nrm = r * r * Math.log( r );
		}
		return nrm;
	}

	/*
	 * Computes the kernel from a displacement vector, more efficiently
	 * than the naive way (avoids a square root).
	 */
	public static double r2LogrFromDisplacement( final double[] displacement )
	{
		double s = 0; // sum of squared errors
		for ( int d = 0; d < displacement.length; d++ )
			s += displacement[ d ] * displacement[ d ];

		if ( s <= EPS )
			return 0;

		return 0.5 * s * Math.log( s );
	}

}
