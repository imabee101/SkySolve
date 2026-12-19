pub mod bridge;
pub mod ephemeris;
pub mod geophys;
pub mod nav;
pub mod nmea;
pub mod pack;
pub mod perception;
pub mod raw;
pub mod sky;
pub mod vision;
pub type V = nalgebra::Vector3<f64>;
pub type M = nalgebra::Matrix3<f64>;
pub type Res<T> = Result<T, &'static str>;
pub fn mat(a: [[f64; 3]; 3]) -> M {
    M::from_columns(&a.map(V::from)).transpose()
}
pub fn rows(a: M) -> [[f64; 3]; 3] {
    let r = a.transpose();
    [r.column(0).into(), r.column(1).into(), r.column(2).into()]
}
