export surface_gradient!

# the face gradient (∂φ/∂n) n of φ along the cell centres, after the face values of φ and their conditions
function surface_gradient!(mesh, gradf, phif, phi, BCs, time)
    interpolate!(mesh, phif, phi)
    correct_boundaries!(mesh, phif, phi, BCs, time)
    face_term!(mesh, gradf, (face, φ, φf) -> two_point_gradient(φ, φf, face)*face.normal, phi, phif;
        partner=identity)
end
