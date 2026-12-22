* added: Face groups: named faces inside a UNV mesh, or `add_facegroup!(mesh, :plate, shape)`, are labels that change no result; `facegroups` lists them.
* added: `add_baffle(mesh, :plate)` makes a face group a wall of zero thickness, with one condition for both sides.
* added: OpenFOAM `faceZones` are read as face groups, serial or decomposed, and written with the mesh by `Output(format=OpenFOAM())`.
* fixed: UNV meshes with a named face inside the mesh, an outer face in no group or a face in two groups left cells open without a message.
* changed: UNV readers refuse outer faces in no group and faces in two groups.
* changed: Partition files (`rank_<r>.xdm`) carry the face groups: regenerate them with `partition_mesh`.
